"""Flax Linen Transformer and Conformer Encoders with Conv2D subsampling, RoPE, and streaming causality."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.types import Array, Bool, Float, Int, typechecked


# ---------------------------------------------------------------------------
# Functional primitives (subsampling lengths, masks, RoPE, padding)
# ---------------------------------------------------------------------------


@typechecked
def subsampled_lengths(
    lengths: Int[Array, "batch"],
    subsampling_factor: int = 4,
) -> Int[Array, "batch"]:
    """Compute output frame lengths after 4x (2x stride-2) or 8x (3x stride-2) Conv2D."""
    if subsampling_factor not in (4, 8):
        raise ValueError(f"subsampling_factor must be 4 or 8, got {subsampling_factor}")
    return (lengths + subsampling_factor - 1) // subsampling_factor


@typechecked
def build_attention_mask(
    padding_mask: Bool[Array, "batch time"],
    causal: bool = False,
    left_context: int | None = None,
    right_context: int | None = None,
) -> Bool[Array, "batch 1 time time"]:
    """Build combined padding, causal, and local-window self-attention mask."""
    seq_len = padding_mask.shape[1]
    q_pos = jnp.arange(seq_len)[:, None]
    k_pos = jnp.arange(seq_len)[None, :]
    time_mask = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)

    eff_right = 0 if (causal and right_context is None) else right_context
    if eff_right is not None:
        if eff_right < 0:
            raise ValueError(f"right_context must be >= 0, got {eff_right}")
        time_mask = time_mask & (k_pos <= q_pos + eff_right)

    if left_context is not None:
        if left_context < 0:
            raise ValueError(f"left_context must be >= 0, got {left_context}")
        time_mask = time_mask & (k_pos >= q_pos - left_context)

    return padding_mask[:, None, None, :] & time_mask[None, None, :, :]


@typechecked
def apply_rope(
    x: Float[Array, "batch time heads head_dim"],
    positions: Float[Array, "time"] | None = None,
    base: float = 10000.0,
) -> Float[Array, "batch time heads head_dim"]:
    """Apply Rotary Position Embeddings (RoPE) in float32 along the time axis."""
    seq_len, head_dim = x.shape[1], x.shape[3]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")

    half_dim = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half_dim, dtype=jnp.float32) / half_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32) if positions is None else positions.astype(jnp.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)[None, :, None, :]
    sin = jnp.sin(angles)[None, :, None, :]

    x_f32 = x.astype(jnp.float32)
    x1, x2 = x_f32[..., :half_dim], x_f32[..., half_dim:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(x.dtype)


def _mask_padded(x: Array, padding_mask: Bool[Array, "batch time"]) -> Array:
    """Zero out padded time steps while preserving ``x.dtype``."""
    return jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))


# ---------------------------------------------------------------------------
# Compact Linen layer helpers (keep float32 master weights + exact param names)
# ---------------------------------------------------------------------------


def _dense(features: int, dtype: Any, name: str, use_bias: bool = True) -> nn.Dense:
    return nn.Dense(
        features=features, use_bias=use_bias, dtype=dtype, param_dtype=jnp.float32, name=name
    )


def _norm(dtype: Any, name: str) -> nn.LayerNorm:
    return nn.LayerNorm(dtype=dtype, param_dtype=jnp.float32, name=name)


def _ffn_sublayer(
    x: Array,
    *,
    d_model: int,
    d_ff: int,
    dropout_rate: float,
    activation: Callable[[Array], Array],
    dtype: Any,
    prefix: str,
    deterministic: bool,
) -> Array:
    """Pre-LN Feed-Forward sublayer preserving ``{prefix}_{norm,in,out}`` param names."""
    h = _norm(dtype, f"{prefix}_norm")(x)
    h = activation(_dense(d_ff, dtype, f"{prefix}_in")(h))
    h = nn.Dropout(rate=dropout_rate)(h, deterministic=deterministic)
    h = _dense(d_model, dtype, f"{prefix}_out")(h)
    return nn.Dropout(rate=dropout_rate)(h, deterministic=deterministic)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class Conv2dSubsampling(nn.Module):
    """2-layer (4x) or 3-layer (8x) stride-2 Conv2D subsampling stem."""

    d_model: int
    conv_channels: int = 64
    dropout_rate: float = 0.1
    causal: bool = False
    subsampling_factor: int = 4
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        if self.subsampling_factor not in (4, 8):
            raise ValueError(
                f"subsampling_factor must be 4 or 8, got {self.subsampling_factor}"
            )
        num_convs = 3 if self.subsampling_factor == 8 else 2
        padding: str | tuple[tuple[int, int], tuple[int, int]] = (
            ((2, 0), (1, 1)) if self.causal else "SAME"
        )

        x = feats.astype(self.dtype)[:, :, :, None]  # (B, T, F, 1)
        for i in range(1, num_convs + 1):
            x = nn.Conv(
                features=self.conv_channels,
                kernel_size=(3, 3),
                strides=(2, 2),
                padding=padding,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name=f"conv{i}",
            )(x)
            x = nn.gelu(x)

        batch, sub_t, sub_f, channels = x.shape
        x = x.reshape((batch, sub_t, sub_f * channels))
        x = _norm(self.dtype, "out_norm")(_dense(self.d_model, self.dtype, "out_proj")(x))
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return x, subsampled_lengths(lengths, subsampling_factor=self.subsampling_factor)


class RoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with optional RoPE (or NoPE) and causal/local windowing."""

    d_model: int
    num_heads: int
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    use_rope: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        batch, seq_len, _ = x.shape
        head_dim = self.d_model // self.num_heads

        qkv = _dense(3 * self.d_model, self.dtype, "qkv_proj", use_bias=False)(x)
        q, k, v = jnp.split(qkv.reshape((batch, seq_len, 3, self.num_heads, head_dim)), 3, axis=2)
        q, k, v = q[:, :, 0], k[:, :, 0], v[:, :, 0]

        if self.use_rope:
            q, k = apply_rope(q), apply_rope(k)

        scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
        scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale
        attn_mask = build_attention_mask(
            padding_mask,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
        )
        scores = jnp.where(attn_mask, scores, jnp.asarray(-1e9, dtype=jnp.float32))

        weights = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
        weights = nn.Dropout(rate=self.dropout_rate)(weights, deterministic=deterministic)
        context = jnp.einsum("bhts,bshd->bthd", weights, v).reshape((batch, seq_len, self.d_model))
        return _dense(self.d_model, self.dtype, "out_proj")(context)


class ConformerConvModule(nn.Module):
    """Conformer depthwise convolution module with GLU and optional causal padding."""

    d_model: int
    kernel_size: int = 15
    dropout_rate: float = 0.1
    causal: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        if not self.causal and self.kernel_size % 2 == 0:
            raise ValueError(
                f"Non-causal ConformerConvModule requires odd kernel_size, got {self.kernel_size}"
            )
        h = _dense(2 * self.d_model, self.dtype, "pw_conv1")(_norm(self.dtype, "norm")(x))
        a, b = jnp.split(h, 2, axis=-1)
        h = _mask_padded(a * jax.nn.sigmoid(b), padding_mask)

        padding: str | tuple[tuple[int, int]] = ((self.kernel_size - 1, 0),) if self.causal else "SAME"
        h = nn.Conv(
            features=self.d_model,
            kernel_size=(self.kernel_size,),
            padding=padding,
            feature_group_count=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="dw_conv",
        )(h)
        h = nn.silu(_norm(self.dtype, "conv_norm")(h))
        h = _dense(self.d_model, self.dtype, "pw_conv2")(h)
        return nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)


# ---------------------------------------------------------------------------
# Encoder layers & full stacks
# ---------------------------------------------------------------------------


class TransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer block with optional causal/local RoPE attention."""

    d_model: int
    num_heads: int
    d_ff: int
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    use_rope: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        attn = RoPEMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
            use_rope=self.use_rope,
            dtype=self.dtype,
            name="self_attn",
        )(_norm(self.dtype, "attn_norm")(x), padding_mask=padding_mask, deterministic=deterministic)
        x = x + nn.Dropout(rate=self.dropout_rate)(attn, deterministic=deterministic)

        x = x + _ffn_sublayer(
            x,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            activation=nn.gelu,
            dtype=self.dtype,
            prefix="ffn",
            deterministic=deterministic,
        )
        return _mask_padded(x, padding_mask)


class ConformerEncoderLayer(nn.Module):
    """Macaron-style Conformer block with optional causal streaming and local attention."""

    d_model: int
    num_heads: int
    d_ff: int
    conv_kernel_size: int = 15
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    use_rope: bool = True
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

        x = x + half * _ffn_sublayer(
            x,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            activation=nn.silu,
            dtype=self.dtype,
            prefix="ffn1",
            deterministic=deterministic,
        )

        attn = RoPEMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
            use_rope=self.use_rope,
            dtype=self.dtype,
            name="self_attn",
        )(_norm(self.dtype, "attn_norm")(x), padding_mask=padding_mask, deterministic=deterministic)
        x = x + nn.Dropout(rate=self.dropout_rate)(attn, deterministic=deterministic)

        x = x + ConformerConvModule(
            d_model=self.d_model,
            kernel_size=self.conv_kernel_size,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            dtype=self.dtype,
            name="conv_module",
        )(x, padding_mask=padding_mask, deterministic=deterministic)

        x = x + half * _ffn_sublayer(
            x,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            activation=nn.silu,
            dtype=self.dtype,
            prefix="ffn2",
            deterministic=deterministic,
        )
        return _mask_padded(_norm(self.dtype, "out_norm")(x), padding_mask)


def _encode_stack(
    feats: Float[Array, "batch time feat"],
    feat_lengths: Int[Array, "batch"],
    *,
    d_model: int,
    conv_channels: int,
    dropout_rate: float,
    causal: bool,
    subsampling_factor: int,
    dtype: Any,
    num_layers: int,
    make_layer: Callable[[int], nn.Module],
    deterministic: bool,
) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
    """Shared Conv2D subsampling -> N encoder layers -> final LayerNorm pipeline."""
    x, enc_lengths = Conv2dSubsampling(
        d_model=d_model,
        conv_channels=conv_channels,
        dropout_rate=dropout_rate,
        causal=causal,
        subsampling_factor=subsampling_factor,
        dtype=dtype,
        name="subsampling",
    )(feats, feat_lengths, deterministic=deterministic)

    padding_mask = jnp.arange(x.shape[1])[None, :] < enc_lengths[:, None]
    x = _mask_padded(x, padding_mask)
    for i in range(num_layers):
        x = make_layer(i)(x, padding_mask=padding_mask, deterministic=deterministic)
    return _mask_padded(_norm(dtype, "final_norm")(x), padding_mask), enc_lengths


class TransformerEncoder(nn.Module):
    """Speech Transformer Encoder with 4x/8x Conv2D subsampling and optional streaming mode."""

    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 6
    d_ff: int = 768
    conv_channels: int = 64
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    subsampling_factor: int = 4
    use_rope: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        return _encode_stack(
            feats,
            feat_lengths,
            d_model=self.d_model,
            conv_channels=self.conv_channels,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            subsampling_factor=self.subsampling_factor,
            dtype=self.dtype,
            num_layers=self.num_layers,
            make_layer=lambda i: TransformerEncoderLayer(
                d_model=self.d_model,
                num_heads=self.num_heads,
                d_ff=self.d_ff,
                dropout_rate=self.dropout_rate,
                causal=self.causal,
                left_context=self.left_context,
                right_context=self.right_context,
                use_rope=self.use_rope,
                dtype=self.dtype,
                name=f"layer_{i}",
            ),
            deterministic=deterministic,
        )


class ConformerEncoder(nn.Module):
    """Speech Conformer Encoder with 4x/8x Conv2D subsampling and optional streaming causality."""

    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 8
    d_ff: int = 1024
    conv_channels: int = 64
    conv_kernel_size: int = 15
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    subsampling_factor: int = 4
    use_rope: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        return _encode_stack(
            feats,
            feat_lengths,
            d_model=self.d_model,
            conv_channels=self.conv_channels,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            subsampling_factor=self.subsampling_factor,
            dtype=self.dtype,
            num_layers=self.num_layers,
            make_layer=lambda i: ConformerEncoderLayer(
                d_model=self.d_model,
                num_heads=self.num_heads,
                d_ff=self.d_ff,
                conv_kernel_size=self.conv_kernel_size,
                dropout_rate=self.dropout_rate,
                causal=self.causal,
                left_context=self.left_context,
                right_context=self.right_context,
                use_rope=self.use_rope,
                dtype=self.dtype,
                name=f"layer_{i}",
            ),
            deterministic=deterministic,
        )
