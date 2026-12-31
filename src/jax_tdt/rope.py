"""Rotary Position Embeddings (RoPE) for streaming and offline attention modules."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float
import typeguard


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def apply_rope(
    x: Float[Array, "batch time heads head_dim"],
    positions: Float[Array, "time"] | None = None,
    base: float = 10000.0,
) -> Float[Array, "batch time heads head_dim"]:
    """Apply Rotary Position Embeddings (RoPE) in float32 along the time axis.

    Rotations are computed in `float32` regardless of `x.dtype` (e.g.
    `bfloat16`) to preserve trigonometric phase accuracy over long sequences.

    Args:
        x: Query or key tensor of shape `(batch, time, heads, head_dim)`.
        positions: Optional 1D position indices of shape `(time,)`. Defaults
            to `0, 1, ..., time - 1`. Pass explicit positions for incremental
            KV-cache stepping or relative local-window offsets.
        base: Geometric frequency base (default `10000.0`).
    """
    seq_len, head_dim = x.shape[1], x.shape[3]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")

    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        base ** (jnp.arange(0, half_dim, dtype=jnp.float32) / half_dim)
    )
    pos = (
        jnp.arange(seq_len, dtype=jnp.float32)
        if positions is None
        else positions.astype(jnp.float32)
    )
    angles = pos[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)[None, :, None, :]
    sin = jnp.sin(angles)[None, :, None, :]

    x_f32 = x.astype(jnp.float32)
    x1, x2 = x_f32[..., :half_dim], x_f32[..., half_dim:]
    return jnp.concatenate(
        [x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1
    ).astype(x.dtype)
