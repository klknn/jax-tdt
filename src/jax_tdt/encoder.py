"""Composition-based speech encoders (Transformer and Conformer)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import flax.linen as nn
from jax import typing as jax_typing
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Bool, Float, Int
import typeguard

from jax_tdt import layers


class TransformerEncoderLayer(nn.Module):
    """Transformer block composing self-attention and GELU feed-forward."""

    attn: layers.MultiHeadSelfAttention
    ffn: layers.FeedForward

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        x = x + self.attn(
            x, padding_mask=padding_mask, deterministic=deterministic
        )
        x = x + self.ffn(x, deterministic=deterministic)
        return layers.mask_padded(x, padding_mask)


class ConformerEncoderLayer(nn.Module):
    """Macaron Conformer block composing FFN1, self-attention, conv, and FFN2."""

    ffn1: layers.FeedForward
    attn: layers.MultiHeadSelfAttention
    conv: layers.ConformerConvModule
    ffn2: layers.FeedForward
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        half = jnp.asarray(0.5, dtype=x.dtype)
        x = x + half * self.ffn1(x, deterministic=deterministic)
        x = x + self.attn(
            x, padding_mask=padding_mask, deterministic=deterministic
        )
        x = x + self.conv(
            x, padding_mask=padding_mask, deterministic=deterministic
        )
        x = x + half * self.ffn2(x, deterministic=deterministic)
        x = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="out_norm"
        )(x)
        return layers.mask_padded(x, padding_mask)


class ScannedBlockStack(nn.Module):
    """Repeat a homogeneous encoder block via nn.remat_scan.

    Gives constant XLA compile time in depth (stacks parameters along axis 0
    with shape (num_layers, ...)) and, when remat=True, rematerializes
    per-layer activations during backprop for O(1) depth activation memory.
    """

    block: nn.Module
    num_layers: int
    remat: bool = True

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")

        def _body(
            blk: nn.Module, carry: tuple[Array, Array]
        ) -> tuple[Array, Array]:
            h, mask = carry
            return blk(h, padding_mask=mask, deterministic=deterministic), mask

        step_fn = nn.remat(_body, prevent_cse=False) if self.remat else _body
        scanned = nn.remat_scan(
            step_fn,
            lengths=(self.num_layers,),
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
        )
        out, _ = scanned(self.block, (x, padding_mask))
        return out


class SpeechEncoder(nn.Module):
    """Generic composed speech encoder: frontend -> blocks -> final_norm."""

    frontend: nn.Module
    blocks: nn.Module | Sequence[nn.Module]
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        x, enc_lengths = self.frontend(
            feats, feat_lengths, deterministic=deterministic
        )
        padding_mask = jnp.arange(x.shape[1])[None, :] < enc_lengths[:, None]
        x = layers.mask_padded(x, padding_mask)
        if isinstance(self.blocks, nn.Module):
            x = self.blocks(
                x, padding_mask=padding_mask, deterministic=deterministic
            )
        else:
            for block in self.blocks:
                x = block(
                    x, padding_mask=padding_mask, deterministic=deterministic
                )
        x = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="final_norm"
        )(x)
        return layers.mask_padded(x, padding_mask), enc_lengths


def _build_speech_encoder(
    make_block: Callable[[], nn.Module],
    *,
    d_model: int,
    num_layers: int,
    conv_channels: int,
    dropout_rate: float,
    causal: bool,
    subsampling_factor: int,
    scan_layers: bool,
    remat: bool,
    dtype: jax_typing.DTypeLike,
) -> SpeechEncoder:
    frontend = layers.Conv2dSubsampling(
        d_model=d_model,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        dtype=dtype,
    )
    blocks: nn.Module | Sequence[nn.Module] = (
        ScannedBlockStack(
            block=make_block(), num_layers=num_layers, remat=remat
        )
        if scan_layers
        else tuple(make_block() for _ in range(num_layers))
    )
    return SpeechEncoder(frontend=frontend, blocks=blocks, dtype=dtype)


def build_transformer_encoder(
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
    scan_layers: bool = False,
    remat: bool = False,
    dtype: jax_typing.DTypeLike = jnp.float32,
) -> SpeechEncoder:
    """Compose a speech Transformer SpeechEncoder."""

    def _make_block() -> TransformerEncoderLayer:
        return TransformerEncoderLayer(
            attn=layers.MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                causal=causal,
                left_context=left_context,
                right_context=right_context,
                use_rope=use_rope,
                dtype=dtype,
            ),
            ffn=layers.FeedForward(d_model, d_ff, "gelu", dropout_rate, dtype),
        )

    return _build_speech_encoder(
        _make_block,
        d_model=d_model,
        num_layers=num_layers,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        scan_layers=scan_layers,
        remat=remat,
        dtype=dtype,
    )


def build_conformer_encoder(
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
    scan_layers: bool = False,
    remat: bool = False,
    dtype: jax_typing.DTypeLike = jnp.float32,
) -> SpeechEncoder:
    """Compose a speech Conformer SpeechEncoder."""

    def _make_block() -> ConformerEncoderLayer:
        return ConformerEncoderLayer(
            ffn1=layers.FeedForward(d_model, d_ff, "silu", dropout_rate, dtype),
            attn=layers.MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                causal=causal,
                left_context=left_context,
                right_context=right_context,
                use_rope=use_rope,
                dtype=dtype,
            ),
            conv=layers.ConformerConvModule(
                d_model, conv_kernel_size, dropout_rate, causal, dtype
            ),
            ffn2=layers.FeedForward(d_model, d_ff, "silu", dropout_rate, dtype),
            dtype=dtype,
        )

    return _build_speech_encoder(
        _make_block,
        d_model=d_model,
        num_layers=num_layers,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        scan_layers=scan_layers,
        remat=remat,
        dtype=dtype,
    )
