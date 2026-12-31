"""Token-and-Duration Transducer (TDT) Joint Network in Flax Linen."""

from __future__ import annotations

import flax.linen as nn
from jax import typing as jax_typing
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float
import typeguard


class TDTJoiner(nn.Module):
    """Joint network producing independent token and duration logits."""

    vocab_size: int
    num_durations: int
    joint_dim: int = 256
    dropout_rate: float = 0.1
    dtype: jax_typing.DTypeLike = jnp.float32

    def setup(self) -> None:
        def dense(feat: int, name: str) -> nn.Dense:
            return nn.Dense(
                features=feat,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name=name,
            )

        self.enc_proj = dense(self.joint_dim, "enc_proj")
        self.pred_proj = dense(self.joint_dim, "pred_proj")
        self.dropout = nn.Dropout(rate=self.dropout_rate)
        self.token_head = dense(self.vocab_size, "token_head")
        self.duration_head = dense(self.num_durations, "duration_head")

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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
        joint_h = nn.tanh(
            self.enc_proj(enc_out)[:, :, None, :]
            + self.pred_proj(pred_out)[:, None, :, :]
        )
        joint_h = self.dropout(joint_h, deterministic=deterministic)
        return self.token_head(joint_h), self.duration_head(joint_h)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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
        return self.token_head(joint_h), self.duration_head(joint_h)
