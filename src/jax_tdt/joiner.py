"""Token-and-Duration Transducer (TDT) Joint Network in Flax Linen."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax.numpy as jnp

from jax_tdt.types import Array, Float, typechecked


class TDTJoiner(nn.Module):
    """Joint network producing independent token and duration logits."""

    vocab_size: int
    num_durations: int
    joint_dim: int = 256
    dropout_rate: float = 0.1
    dtype: Any = jnp.float32

    def setup(self) -> None:
        self.enc_proj = nn.Dense(
            features=self.joint_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="enc_proj",
        )
        self.pred_proj = nn.Dense(
            features=self.joint_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="pred_proj",
        )
        self.dropout = nn.Dropout(rate=self.dropout_rate)
        self.token_head = nn.Dense(
            features=self.vocab_size,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_head",
        )
        self.duration_head = nn.Dense(
            features=self.num_durations,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="duration_head",
        )

    @typechecked
    def __call__(
        self,
        enc_out: Float[Array, "batch time enc_dim"],
        pred_out: Float[Array, "batch target_plus_1 pred_dim"],
        deterministic: bool = True,
    ) -> tuple[
        Float[Array, "batch time target_plus_1 vocab"],
        Float[Array, "batch time target_plus_1 num_durations"],
    ]:
        """Compute full lattice token and duration logits for training."""
        enc_h = self.enc_proj(enc_out)    # (B, T, J)
        pred_h = self.pred_proj(pred_out)  # (B, U+1, J)
        joint_h = nn.tanh(enc_h[:, :, None, :] + pred_h[:, None, :, :])
        joint_h = self.dropout(joint_h, deterministic=deterministic)
        token_logits = self.token_head(joint_h)
        duration_logits = self.duration_head(joint_h)
        return token_logits, duration_logits

    @typechecked
    def join_step(
        self,
        enc_frame: Float[Array, "batch enc_dim"],
        pred_vec: Float[Array, "batch pred_dim"],
    ) -> tuple[
        Float[Array, "batch vocab"],
        Float[Array, "batch num_durations"],
    ]:
        """Compute single-step token and duration logits for decoding."""
        joint_h = nn.tanh(self.enc_proj(enc_frame) + self.pred_proj(pred_vec))
        token_logits = self.token_head(joint_h)
        duration_logits = self.duration_head(joint_h)
        return token_logits, duration_logits
