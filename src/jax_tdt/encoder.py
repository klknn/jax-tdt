"""Flax Linen Transformer and Conformer Encoders with Conv2D subsampling, RoPE, and streaming causality."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.types import Array, Bool, Float, Int, typechecked


@typechecked
def subsampled_lengths(
    lengths: Int[Array, "batch"],
    subsampling_factor: int = 4,
) -> Int[Array, "batch"]:
    """Compute output frame lengths after 2 (4x) or 3 (8x) stride-2 convolutions."""
    if subsampling_factor not in (4, 8):
        raise ValueError(
            f"subsampling_factor must be 4 or 8, got {subsampling_factor}"
        )
    out = (lengths + 1) // 2
    out = (out + 1) // 2
    if subsampling_factor == 8:
        out = (out + 1) // 2
    return out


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
    cos = jnp.cos(angles)[None, :, None, :]
    sin = jnp.sin(angles)[None, :, None, :]

    # Apply rotary rotation in float32 to preserve phase accuracy under bfloat16/long-form streams
    x_f32 = x.astype(jnp.float32)
    x1 = x_f32[..., :half_dim]
    x2 = x_f32[..., half_dim:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return jnp.concatenate([out1, out2], axis=-1).astype(x.dtype)


class Conv2dSubsampling(nn.Module):
    """2-layer (4x) or 3-layer (8x) Conv2D subsampling stem.

    When ``causal=True``, time-axis convolutions use strictly left-only padding
    ``((2, 0), (1, 1))`` so output frame ``t`` never depends on future input
    frames while preserving the exact ``(T + 1) // 2`` length formula per layer.
    """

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
        x = feats.astype(self.dtype)[:, :, :, None]  # (B, T, F, 1)
        conv_padding: str | tuple[tuple[int, int], tuple[int, int]] = (
            ((2, 0), (1, 1)) if self.causal else "SAME"
        )

        x = nn.Conv(
            features=self.conv_channels,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=conv_padding,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="conv1",
        )(x)
        x = nn.gelu(x)

        x = nn.Conv(
            features=self.conv_channels,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=conv_padding,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="conv2",
        )(x)
        x = nn.gelu(x)

        if self.subsampling_factor == 8:
            x = nn.Conv(
                features=self.conv_channels,
                kernel_size=(3, 3),
                strides=(2, 2),
                padding=conv_padding,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="conv3",
            )(x)
            x = nn.gelu(x)

        batch, sub_t, sub_f, channels = x.shape
        x = x.reshape((batch, sub_t, sub_f * channels))
        x = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(x)
        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="out_norm")(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)

        out_lengths = subsampled_lengths(
            lengths, subsampling_factor=self.subsampling_factor
        )
        return x, out_lengths


class RoPEMultiHeadAttention(nn.Module):
    """Multi-head self-attention with optional RoPE (or NoPE) and streaming causal/local windowing."""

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
        head_dim = self.d_model // self.num_heads
        batch, seq_len, _ = x.shape

        qkv = nn.Dense(
            features=3 * self.d_model,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="qkv_proj",
        )(x)
        qkv = qkv.reshape((batch, seq_len, 3, self.num_heads, head_dim))
        q = qkv[:, :, 0, :, :]
        k = qkv[:, :, 1, :, :]
        v = qkv[:, :, 2, :, :]

        if self.use_rope:
            q = _apply_rope(q)
            k = _apply_rope(k)

        scale = jnp.asarray(1.0 / (head_dim**0.5), dtype=jnp.float32)
        scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale

        attn_mask = build_attention_mask(
            padding_mask=padding_mask,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
        )
        scores = jnp.where(attn_mask, scores, jnp.array(-1e9, dtype=jnp.float32))

        attn_weights = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
        attn_weights = nn.Dropout(rate=self.dropout_rate)(
            attn_weights, deterministic=deterministic
        )

        context = jnp.einsum("bhts,bshd->bthd", attn_weights, v)
        context = context.reshape((batch, seq_len, self.d_model))
        out = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(context)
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
        # Self-attention sublayer
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="attn_norm")(x)
        h = RoPEMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
            use_rope=self.use_rope,
            dtype=self.dtype,
            name="self_attn",
        )(h, padding_mask=padding_mask, deterministic=deterministic)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        # Feed-forward sublayer
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="ffn_norm")(x)
        h = nn.Dense(
            features=self.d_ff,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn_in",
        )(h)
        h = nn.gelu(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn_out",
        )(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))
        return x


class TransformerEncoder(nn.Module):
    """Speech Transformer Encoder with 4x/8x Conv2D subsampling and optional streaming mode.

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
        x, enc_lengths = Conv2dSubsampling(
            d_model=self.d_model,
            conv_channels=self.conv_channels,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            subsampling_factor=self.subsampling_factor,
            dtype=self.dtype,
            name="subsampling",
        )(feats, feat_lengths, deterministic=deterministic)

        sub_t = x.shape[1]
        padding_mask = jnp.arange(sub_t)[None, :] < enc_lengths[:, None]
        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))

        for i in range(self.num_layers):
            x = TransformerEncoderLayer(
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
            )(x, padding_mask=padding_mask, deterministic=deterministic)

        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="final_norm")(x)
        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))
        return x, enc_lengths


class ConformerConvModule(nn.Module):
    """Conformer convolution module with GLU and optional strict causal depthwise conv."""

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

        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="norm")(x)
        h = nn.Dense(
            features=2 * self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="pw_conv1",
        )(h)
        a, b = jnp.split(h, 2, axis=-1)
        h = a * jax.nn.sigmoid(b)
        h = jnp.where(padding_mask[:, :, None], h, jnp.zeros((), dtype=h.dtype))

        conv_padding: str | tuple[tuple[int, int]] = (
            ((self.kernel_size - 1, 0),) if self.causal else "SAME"
        )
        h = nn.Conv(
            features=self.d_model,
            kernel_size=(self.kernel_size,),
            padding=conv_padding,
            feature_group_count=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="dw_conv",
        )(h)
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="conv_norm")(h)
        h = nn.silu(h)
        h = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="pw_conv2",
        )(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        return h


class ConformerEncoderLayer(nn.Module):
    """Macaron-style Conformer block supporting strict causal streaming and local attention."""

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
        # 1. First half-step feed-forward module
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="ffn1_norm")(x)
        h = nn.Dense(
            features=self.d_ff,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn1_in",
        )(h)
        h = nn.silu(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn1_out",
        )(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + jnp.asarray(0.5, dtype=x.dtype) * h

        # 2. Multi-head self-attention module
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="attn_norm")(x)
        h = RoPEMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
            use_rope=self.use_rope,
            dtype=self.dtype,
            name="self_attn",
        )(h, padding_mask=padding_mask, deterministic=deterministic)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        # 3. Convolution module
        h = ConformerConvModule(
            d_model=self.d_model,
            kernel_size=self.conv_kernel_size,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            dtype=self.dtype,
            name="conv_module",
        )(x, padding_mask=padding_mask, deterministic=deterministic)
        x = x + h

        # 4. Second half-step feed-forward module
        h = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="ffn2_norm")(x)
        h = nn.Dense(
            features=self.d_ff,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn2_in",
        )(h)
        h = nn.silu(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(
            features=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn2_out",
        )(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + jnp.asarray(0.5, dtype=x.dtype) * h

        # 5. Final block LayerNorm and padding mask
        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="out_norm")(x)
        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))
        return x


class ConformerEncoder(nn.Module):
    """Speech Conformer Encoder with 4x/8x Conv2D subsampling and optional streaming causality.

    Satisfies :class:`jax_tdt.protocols.EncoderProtocol`. Setting ``causal=True``
    makes Conv2D subsampling, RoPE self-attention, and every depthwise convolution
    strictly causal (zero future leakage).
    """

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
        x, enc_lengths = Conv2dSubsampling(
            d_model=self.d_model,
            conv_channels=self.conv_channels,
            dropout_rate=self.dropout_rate,
            causal=self.causal,
            subsampling_factor=self.subsampling_factor,
            dtype=self.dtype,
            name="subsampling",
        )(feats, feat_lengths, deterministic=deterministic)

        sub_t = x.shape[1]
        padding_mask = jnp.arange(sub_t)[None, :] < enc_lengths[:, None]
        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))

        for i in range(self.num_layers):
            x = ConformerEncoderLayer(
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
            )(x, padding_mask=padding_mask, deterministic=deterministic)

        x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32, name="final_norm")(x)
        x = jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))
        return x, enc_lengths
