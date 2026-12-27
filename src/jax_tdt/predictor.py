"""Stateless (embedding-only) Prediction Network in Flax Linen.

Follows Ghodsi et al. (2020) and Xu et al. (2023): the prediction network
contains only an embedding lookup table (no RNN/LSTM/Conv/Dense layers) and
concatenates the embeddings of the last ``context_size`` emitted tokens.
Implements :class:`jax_tdt.protocols.PredictionNetworkProtocol`.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp

from jax_tdt.types import Array, Float, Int, PyTree, typechecked


class StatelessPredictionNetwork(nn.Module):
    """Embedding-only stateless prediction network for Transducers / TDT."""

    vocab_size: int
    embed_dim: int = 64
    context_size: int = 2
    blank_id: int = 0

    def setup(self) -> None:
        if self.context_size < 1:
            raise ValueError(f"context_size must be >= 1, got {self.context_size}")
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name="token_embed",
        )

    @property
    def output_dim(self) -> int:
        return self.embed_dim * self.context_size

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        """Embed all target history windows for u = 0 .. U.

        For context_size = 2:
            u = 0 -> [blank, blank]
            u = 1 -> [blank, y_0]
            u = 2 -> [y_0, y_1]
            ...
            u = U -> [y_{U-2}, y_{U-1}]
        """
        del deterministic  # embedding-only predictor has no stochastic layers
        batch, target_len = targets.shape
        prefix = jnp.full((batch, self.context_size), self.blank_id, dtype=targets.dtype)
        padded = jnp.concatenate([prefix, targets], axis=1)  # (B, U + C)
        embedded = self.embedding(padded)  # (B, U + C, E)

        slices = [
            embedded[:, offset : offset + target_len + 1, :]
            for offset in range(self.context_size)
        ]
        return jnp.concatenate(slices, axis=-1)

    @typechecked
    def predict_context(
        self,
        context_tokens: Int[Array, "batch context"],
    ) -> Float[Array, "batch pred_dim"]:
        """Embed a fixed-length context window of the last ``context_size`` tokens."""
        if context_tokens.shape[1] != self.context_size:
            raise ValueError(
                f"Expected context_tokens.shape[1] == {self.context_size}, "
                f"got {context_tokens.shape[1]}"
            )
        emb = self.embedding(context_tokens)  # (B, C, E)
        return emb.reshape((context_tokens.shape[0], self.context_size * self.embed_dim))

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Initialize context window with ``blank_id`` and return initial embedding."""
        context = jnp.full((batch_size, self.context_size), self.blank_id, dtype=jnp.int32)
        pred_vec = self.predict_context(context)
        return pred_vec, context

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Shift the rolling token context window by one emitted token and re-embed."""
        del deterministic
        prev_context: Int[Array, "batch context"] = state  # type: ignore[assignment]
        if self.context_size == 1:
            new_context = token[:, None]
        else:
            new_context = jnp.concatenate([prev_context[:, 1:], token[:, None]], axis=1)
        pred_vec = self.predict_context(new_context)
        return pred_vec, new_context
