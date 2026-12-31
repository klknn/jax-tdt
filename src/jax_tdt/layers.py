"""Reusable Flax Linen building blocks composed by encoders and predictors."""

from __future__ import annotations

from collections.abc import Callable

import flax.linen as nn
import jax
from jax import typing as jax_typing
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Bool, Float, Int
import typeguard

from jax_tdt import rope

_ACTIVATIONS: dict[str, Callable[[Array], Array]] = {
    "gelu": nn.gelu,
    "silu": nn.silu,
    "relu": nn.relu,
}


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def subsampled_lengths(
    lengths: Int[Array, "batch"],
    subsampling_factor: int = 4,
) -> Int[Array, "batch"]:
    """Compute output frame lengths after 4x (2x stride-2) or 8x (3x stride-2) Conv2D."""
    if subsampling_factor not in (4, 8):
        raise ValueError(
            f"subsampling_factor must be 4 or 8, got {subsampling_factor}"
        )
    return (lengths + subsampling_factor - 1) // subsampling_factor


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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


def mask_padded(x: Array, padding_mask: Bool[Array, "batch time"]) -> Array:
    """Zero out padded time steps while preserving `x.dtype`."""
    return jnp.where(padding_mask[:, :, None], x, jnp.zeros((), dtype=x.dtype))


class Conv2dSubsampling(nn.Module):
    """2-layer (4x) or 3-layer (8x) stride-2 Conv2D subsampling frontend."""

    d_model: int
    conv_channels: int = 64
    dropout_rate: float = 0.1
    causal: bool = False
    subsampling_factor: int = 4
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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

        x = feats.astype(self.dtype)[:, :, :, None]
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
        x = nn.Dense(
            self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(x)
        x = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="out_norm"
        )(x)
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return x, subsampled_lengths(
            lengths, subsampling_factor=self.subsampling_factor
        )


class FeedForward(nn.Module):
    """Pre-LayerNorm position-wise feed-forward residual block."""

    d_model: int
    d_ff: int
    activation: str = "gelu"
    dropout_rate: float = 0.1
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: Array, deterministic: bool = True) -> Array:
        act = _ACTIVATIONS[self.activation]
        h = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="norm"
        )(x)
        h = act(
            nn.Dense(
                self.d_ff,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="in_proj",
            )(h)
        )
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(
            self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(h)
        return nn.Dropout(rate=self.dropout_rate)(
            h, deterministic=deterministic
        )


class MultiHeadSelfAttention(nn.Module):
    """Pre-LayerNorm multi-head self-attention with optional RoPE and causal/local masking."""

    d_model: int
    num_heads: int
    dropout_rate: float = 0.1
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    use_rope: bool = True
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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

        h = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="norm"
        )(x)
        qkv = nn.Dense(
            3 * self.d_model,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="qkv_proj",
        )(h)
        q, k, v = jnp.split(
            qkv.reshape((batch, seq_len, 3, self.num_heads, head_dim)),
            3,
            axis=2,
        )
        q, k, v = q[:, :, 0], k[:, :, 0], v[:, :, 0]

        if self.use_rope:
            q, k = rope.apply_rope(q), rope.apply_rope(k)

        scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
        scores = (
            jnp.einsum(
                "bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32
            )
            * scale
        )
        mask = build_attention_mask(
            padding_mask,
            causal=self.causal,
            left_context=self.left_context,
            right_context=self.right_context,
        )
        scores = jnp.where(mask, scores, jnp.asarray(-1e9, dtype=jnp.float32))
        weights = nn.Dropout(rate=self.dropout_rate)(
            jax.nn.softmax(scores, axis=-1).astype(self.dtype),
            deterministic=deterministic,
        )
        ctx = jnp.einsum("bhts,bshd->bthd", weights, v).reshape(
            (batch, seq_len, self.d_model)
        )
        out = nn.Dense(
            self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(ctx)
        return nn.Dropout(rate=self.dropout_rate)(
            out, deterministic=deterministic
        )


class ConformerConvModule(nn.Module):
    """Pre-LayerNorm Conformer depthwise convolution module with GLU and causal option."""

    d_model: int
    kernel_size: int = 15
    dropout_rate: float = 0.1
    causal: bool = False
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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
        h = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="norm"
        )(x)
        a, b = jnp.split(
            nn.Dense(
                2 * self.d_model,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="pw_conv1",
            )(h),
            2,
            axis=-1,
        )
        h = mask_padded(a * jax.nn.sigmoid(b), padding_mask)

        padding: str | tuple[tuple[int, int]] = (
            ((self.kernel_size - 1, 0),) if self.causal else "SAME"
        )
        h = nn.Conv(
            features=self.d_model,
            kernel_size=(self.kernel_size,),
            padding=padding,
            feature_group_count=self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="dw_conv",
        )(h)
        h = nn.silu(
            nn.LayerNorm(
                dtype=self.dtype, param_dtype=jnp.float32, name="conv_norm"
            )(h)
        )
        h = nn.Dense(
            self.d_model,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="pw_conv2",
        )(h)
        return nn.Dropout(rate=self.dropout_rate)(
            h, deterministic=deterministic
        )
