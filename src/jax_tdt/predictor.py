"""Prediction Networks (Stateless embedding-only and multi-layer LSTM) in Flax Linen.

Both :class:`StatelessPredictionNetwork` and :class:`LSTMPredictionNetwork`
implement :class:`jax_tdt.protocols.PredictionNetworkProtocol`.
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.types import Array, Float, Int, PyTree, typechecked


class StatelessPredictionNetwork(nn.Module):
    """Embedding-only stateless prediction network for Transducers / TDT."""

    vocab_size: int
    embed_dim: int = 64
    context_size: int = 2
    blank_id: int = 0
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.context_size < 1:
            raise ValueError(f"context_size must be >= 1, got {self.context_size}")
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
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


class LSTMPredictionNetwork(nn.Module):
    """Multi-layer LSTM prediction network for Transducers / TDT.

    Satisfies :class:`jax_tdt.protocols.PredictionNetworkProtocol`. Prepends
    ``blank_id`` as the BOS symbol at ``u = 0`` so full-sequence training
    (``__call__``) and step-by-step decoding (``init_state`` + ``step``) are
    numerically identical.
    """

    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 320
    num_layers: int = 2
    dropout_rate: float = 0.1
    blank_id: int = 0
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_embed",
        )
        self.cells = [
            nn.LSTMCell(
                features=self.hidden_dim,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name=f"lstm_cell_{i}",
            )
            for i in range(self.num_layers)
        ]
        self.dropout = nn.Dropout(rate=self.dropout_rate)

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def _zero_state(
        self, batch_size: int, dtype: Any = jnp.float32
    ) -> tuple[tuple[Array, Array], ...]:
        zeros = jnp.zeros((batch_size, self.hidden_dim), dtype=dtype)
        return tuple((zeros, zeros) for _ in range(self.num_layers))

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        """Run the LSTM stack over ``[blank_id, y_0, ..., y_{U-1}]``."""
        batch = targets.shape[0]
        bos = jnp.full((batch, 1), self.blank_id, dtype=targets.dtype)
        seq = jnp.concatenate([bos, targets], axis=1)  # (B, U + 1)

        h = self.embedding(seq)  # (B, U + 1, E)
        h = self.dropout(h, deterministic=deterministic)

        for layer_idx, cell in enumerate(self.cells):
            init_carry = (
                jnp.zeros((batch, self.hidden_dim), dtype=h.dtype),
                jnp.zeros((batch, self.hidden_dim), dtype=h.dtype),
            )
            # Ensure Flax creates cell parameters before jax.lax.scan traces
            if self.is_initializing():
                cell(init_carry, h[:, 0, :])

            h_time_major = jnp.swapaxes(h, 0, 1)  # (U + 1, B, D)

            def _scan_fn(
                carry: tuple[Array, Array],
                x_t: Array,
                _cell: nn.LSTMCell = cell,
            ) -> tuple[tuple[Array, Array], Array]:
                return _cell(carry, x_t)

            _, y_time_major = jax.lax.scan(_scan_fn, init_carry, h_time_major)
            h = jnp.swapaxes(y_time_major, 0, 1)  # (B, U + 1, H)
            if layer_idx < self.num_layers - 1 or self.dropout_rate > 0.0:
                h = self.dropout(h, deterministic=deterministic)

        return h

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Step the LSTM stack on BOS (``blank_id``) from zero carry."""
        zero_state = self._zero_state(batch_size, dtype=self.dtype)
        bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
        return self.step(bos, zero_state, deterministic=True)

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Advance the multi-layer LSTM carry by one emitted token."""
        carries: tuple[tuple[Array, Array], ...] = state  # type: ignore[assignment]
        h = self.embedding(token)
        h = self.dropout(h, deterministic=deterministic)

        new_carries: list[tuple[Array, Array]] = []
        for layer_idx, (cell, carry_i) in enumerate(zip(self.cells, carries)):
            next_carry, h = cell(carry_i, h)
            new_carries.append(next_carry)
            if layer_idx < self.num_layers - 1 or self.dropout_rate > 0.0:
                h = self.dropout(h, deterministic=deterministic)

        return h, tuple(new_carries)
