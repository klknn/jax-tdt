"""Composition-based Speech Encoders (Transformer & Conformer) in Flax Linen."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import flax.linen as nn
import jax.numpy as jnp

from jax_tdt.layers import (
    ConformerConvModule,
    Conv2dSubsampling,
    FeedForward,
    MultiHeadSelfAttention,
    build_attention_mask,
    mask_padded,
    subsampled_lengths,
)
from jax_tdt.types import Array, Bool, Float, Int, typechecked


class TransformerEncoderLayer(nn.Module):
    """Transformer block composing self-attention and GELU feed-forward sublayers."""

    attn: MultiHeadSelfAttention
    ffn: FeedForward

    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        x = x + self.attn(x, padding_mask=padding_mask, deterministic=deterministic)
        x = x + self.ffn(x, deterministic=deterministic)
        return mask_padded(x, padding_mask)


class ConformerEncoderLayer(nn.Module):
    """Macaron Conformer block composing FFN1, self-attention, depthwise conv, and FFN2."""

    ffn1: FeedForward
    attn: MultiHeadSelfAttention
    conv: ConformerConvModule
    ffn2: FeedForward
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        half = jnp.asarray(0.5, dtype=x.dtype)
        x = x + half * self.ffn1(x, deterministic=deterministic)
        x = x + self.attn(x, padding_mask=padding_mask, deterministic=deterministic)
        x = x + self.conv(x, padding_mask=padding_mask, deterministic=deterministic)
        x = x + half * self.ffn2(x, deterministic=deterministic)
        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="out_norm")(x)
        return mask_padded(x, padding_mask)


class SpeechEncoder(nn.Module):
    """Generic composed speech encoder: ``frontend -> blocks -> final_norm``."""

    frontend: nn.Module
    blocks: Sequence[nn.Module]
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        x, enc_lengths = self.frontend(feats, feat_lengths, deterministic=deterministic)
        padding_mask = jnp.arange(x.shape[1])[None, :] < enc_lengths[:, None]
        x = mask_padded(x, padding_mask)
        for block in self.blocks:
            x = block(x, padding_mask=padding_mask, deterministic=deterministic)
        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="final_norm")(x)
        return mask_padded(x, padding_mask), enc_lengths


def TransformerEncoder(
    d_model: int = 192,
    num_heads: int = 4,
    num_layers: int = 6,
    d_ff: int = 768,
    conv_channels: int = 64,
    dropout_rate: float = 0.1,
    causal: bool = False,
    left_context: int | None = None,
    right_context: int | None = None,
    subsampling_factor: int = 4,
    use_rope: bool = True,
    dtype: Any = jnp.float32,
) -> SpeechEncoder:
    """Compose a speech Transformer :class:`SpeechEncoder`."""
    frontend = Conv2dSubsampling(
        d_model=d_model,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        dtype=dtype,
    )
    blocks = tuple(
        TransformerEncoderLayer(
            attn=MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                causal=causal,
                left_context=left_context,
                right_context=right_context,
                use_rope=use_rope,
                dtype=dtype,
            ),
            ffn=FeedForward(
                d_model=d_model,
                d_ff=d_ff,
                activation="gelu",
                dropout_rate=dropout_rate,
                dtype=dtype,
            ),
        )
        for _ in range(num_layers)
    )
    return SpeechEncoder(frontend=frontend, blocks=blocks, dtype=dtype)


def ConformerEncoder(
    d_model: int = 256,
    num_heads: int = 4,
    num_layers: int = 8,
    d_ff: int = 1024,
    conv_channels: int = 64,
    conv_kernel_size: int = 15,
    dropout_rate: float = 0.1,
    causal: bool = False,
    left_context: int | None = None,
    right_context: int | None = None,
    subsampling_factor: int = 4,
    use_rope: bool = True,
    dtype: Any = jnp.float32,
) -> SpeechEncoder:
    """Compose a speech Conformer :class:`SpeechEncoder`."""
    frontend = Conv2dSubsampling(
        d_model=d_model,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        dtype=dtype,
    )
    blocks = tuple(
        ConformerEncoderLayer(
            ffn1=FeedForward(d_model, d_ff, "silu", dropout_rate, dtype),
            attn=MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                causal=causal,
                left_context=left_context,
                right_context=right_context,
                use_rope=use_rope,
                dtype=dtype,
            ),
            conv=ConformerConvModule(d_model, conv_kernel_size, dropout_rate, causal, dtype),
            ffn2=FeedForward(d_model, d_ff, "silu", dropout_rate, dtype),
            dtype=dtype,
        )
        for _ in range(num_layers)
    )
    return SpeechEncoder(frontend=frontend, blocks=blocks, dtype=dtype)


__all__ = [
    "ConformerConvModule",
    "ConformerEncoder",
    "ConformerEncoderLayer",
    "Conv2dSubsampling",
    "MultiHeadSelfAttention",
    "SpeechEncoder",
    "TransformerEncoder",
    "TransformerEncoderLayer",
    "build_attention_mask",
    "subsampled_lengths",
]
