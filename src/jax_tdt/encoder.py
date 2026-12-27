"""Flax Linen Transformer Encoder with Conv2D subsampling, RoPE, and streaming causal/local attention."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.types import Array, Bool, Float, Int, typechecked


@typechecked
def subsampled_lengths(lengths: Int[Array, "batch"]) -> Int[Array, "batch"]:
    """Compute output frame lengths after two stride-2 convolutions (4x reduction)."""
    l1 = (lengths + 1) // 2
    l2 = (l1 + 1) // 2
    return l2


@typechecked
def build_attention_mask(
    padding_mask: Bool[Array, "batch time"],
    causal: bool = False,
    left_context: int | None = None,
    right_context: int | None = None,
) -> Bool[Array, "batch 1 time time"]:
    """Build combined padding, causal, and local-window self-attention mask.

    A query at position ``i`` can attend to key position ``j`` iff:
    - ``padding_mask[b, j]`` is True,
    - ``j <= i + eff_right`` (if ``causal`` or ``right_context is not None``),
    - ``j >= i - left_context`` (if ``left_context is not None``).
    """
    seq_len = padding_mask.shape[1]
    q_pos = jnp.arange(seq_len)[:, None]  # (T, 1)
    k_pos = jnp.arange(seq_len)[None, :]  # (1, T)

    time_mask = jnp.ones((seq_len, seq_len), dtype=jnp.bool_)

    eff_right: int | None = right_context
    if causal and eff_right is None:
        eff_right = 0
    if eff_right is not None:
        if eff_right < 0:
            raise ValueError(f"right_context must be >= 0, got {eff_right}")
        time_mask = time_mask & (k_pos <= q_pos + eff_right)

    if left_context is not None:
        if left_context < 0:
            raise ValueError(f"left_context must be >= 0, got {left_context}")
        time_mask = time_mask & (k_pos >= q_pos - left_context)

    key_mask = padding_mask[:, None, None, :]  # (B, 1, 1, T)
    return key_mask & time_mask[None, None, :, :]


@typechecked
def _apply_rope(
    x: Float[Array, "batch time heads head_dim"],
    base: float = 10000.0,
) -> Float[Array, "batch time heads head_dim"]:
    """Apply Rotary Position Embeddings (RoPE) along the time axis."""
    seq_len = x.shape[1]
    head_dim = x.shape[3]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")

    half_dim = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half_dim, dtype=jnp.float32) / half_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = positions[:, None] * inv_freq[None, :]  # (time, half_dim)
    cos = jnp.cos(angles)[None, :, None, :].astype(x.dtype)
    sin = jnp.sin(angles)[None, :, None, :].astype(x.dtype)

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return jnp.concatenate([out1, out2], axis=-1)


class Conv2dSubsampling(nn.Module):
    """2-layer Conv2D subsampling stem with 4x time and frequency reduction.

    When ``causal=True``, time-axis convolutions use strictly left-only padding
    ``((2, 0), (1, 1))`` so output frame ``t`` never depends on future input
    frames while preserving the exact ``(T + 1) // 2`` length formula per layer.
    """

    d_model: int
    conv_channels: int = 64
    dropout_rate: float = 0.1
    causal: bool = False

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        x = feats[:, :, :, None]  # (B, T, F, 1)
        conv_padding: str | tuple[tuple[int, int], tuple[int, int]] = (
            ((2, 0), (1, 1)) if self.causal else "SAME"
        )

        x = nn.Conv(
            features=self.conv_channels,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=conv_padding,
            name="conv1",
        )(x)
        x = nn.gelu(x)

        x = nn.Conv(
            features=self.conv_channels,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=conv_padding,
            name="conv2",
        )(x)
        x = nn.gelu(x)

        batch, sub_t, sub_f, channels = x.shape
        x = x.reshape((batch, sub_t, sub_f * channels))
        x = nn.Dense(features=self.d_model, name="out_proj")(x)
        x = nn.LayerNorm(name="out_norm")(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)

        out_lengths = subsampled_lengths(lengths)
        return x, out_lengths


class RoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with RoPE and optional streaming causal/local windowing."""

    d_model: int
    num_heads: int
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None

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
        head_dim = self.d_model // self.num_heads
        batch, seq_len, _ = x.shape

        qkv = nn.Dense(features=3 * self.d_model, use_bias=False, name="qkv_proj")(x)
        qkv = qkv.reshape((batch, seq_len, 3, self.num_heads, head_dim))
        q = qkv[:, :, 0, :, :]
        k = qkv[:, :, 1, :, :]
        v = qkv[:, :, 2, :, :]

        q = _apply_rope(q)
        k = _apply_rope(k)

        scale = 1.0 / jnp.sqrt(jnp.array(head_dim, dtype=x.dtype))
        scores = jnp.einsum("bthd,bshd->bhts", q, k) * scale

        attn_mask = build_attention_mask(
            padding_mask=padding_mask,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
        )
        scores = jnp.where(attn_mask, scores, jnp.array(-1e9, dtype=scores.dtype))

        attn_weights = jax.nn.softmax(scores, axis=-1)
        attn_weights = nn.Dropout(rate=self.dropout_rate)(
            attn_weights, deterministic=deterministic
        )

        context = jnp.einsum("bhts,bshd->bthd", attn_weights, v)
        context = context.reshape((batch, seq_len, self.d_model))
        out = nn.Dense(features=self.d_model, name="out_proj")(context)
        return out


class TransformerEncoderLayer(nn.Module):
    """Pre-LayerNorm Transformer encoder block supporting causal and local attention."""

    d_model: int
    num_heads: int
    d_ff: int
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None

    @nn.compact
    @typechecked
    def __call__(
        self,
        x: Float[Array, "batch time d_model"],
        padding_mask: Bool[Array, "batch time"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time d_model"]:
        # Self-attention sublayer
        h = nn.LayerNorm(name="attn_norm")(x)
        h = RoPEMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
            name="self_attn",
        )(h, padding_mask=padding_mask, deterministic=deterministic)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        # Feed-forward sublayer
        h = nn.LayerNorm(name="ffn_norm")(x)
        h = nn.Dense(features=self.d_ff, name="ffn_in")(h)
        h = nn.gelu(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(features=self.d_model, name="ffn_out")(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        x = jnp.where(padding_mask[:, :, None], x, 0.0)
        return x


class TransformerEncoder(nn.Module):
    """Speech Transformer Encoder with 4x Conv2D subsampling and optional streaming mode.

    Setting ``causal=True`` and ``left_context=<frames>`` makes both the Conv2D
    subsampling stem and every self-attention block strictly causal and local.
    """

    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 6
    d_ff: int = 768
    conv_channels: int = 64
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None

    @nn.compact
    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time d_model"], Int[Array, "batch"]]:
        x, enc_lengths = Conv2dSubsampling(
            d_model=self.d_model,
            conv_channels=self.conv_channels,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            name="subsampling",
        )(feats, feat_lengths, deterministic=deterministic)

        sub_t = x.shape[1]
        padding_mask = jnp.arange(sub_t)[None, :] < enc_lengths[:, None]
        x = jnp.where(padding_mask[:, :, None], x, 0.0)

        for i in range(self.num_layers):
            x = TransformerEncoderLayer(
                d_model=self.d_model,
                num_heads=self.num_heads,
                d_ff=self.d_ff,
                dropout_rate=self.dropout_rate,
                causal=self.causal,
                left_context=self.left_context,
                right_context=self.right_context,
                name=f"layer_{i}",
            )(x, padding_mask=padding_mask, deterministic=deterministic)

        x = nn.LayerNorm(name="final_norm")(x)
        x = jnp.where(padding_mask[:, :, None], x, 0.0)
        return x, enc_lengths
