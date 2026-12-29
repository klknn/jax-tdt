"""Prediction Networks (Stateless, V2 Multi-Head Embedding, LSTM, Local-Attn Transformer) in Flax Linen.

:class:`StatelessPredictionNetwork`, :class:`V2EmbeddingPredictionNetwork`,
:class:`LSTMPredictionNetwork`, and :class:`LocalTransformerPredictionNetwork`
all implement :class:`jax_tdt.protocols.PredictionNetworkProtocol`.
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.encoder import build_attention_mask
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


def _apply_rope_at_positions(
    x: Float[Array, "batch time heads head_dim"],
    positions: Float[Array, "time"],
    base: float = 10000.0,
) -> Float[Array, "batch time heads head_dim"]:
    """Apply RoPE at explicit 1D positions (supports both full sequence and single step)."""
    head_dim = x.shape[3]
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half_dim = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half_dim, dtype=jnp.float32) / half_dim))
    angles = positions[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)[None, :, None, :].astype(x.dtype)
    sin = jnp.sin(angles)[None, :, None, :].astype(x.dtype)
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class _LocalTransformerPredBlock(nn.Module):
    """Single causal local-window Transformer block with exact sliding KV-cache stepping."""

    hidden_dim: int
    num_heads: int
    d_ff: int
    left_context: int
    dropout_rate: float = 0.1
    use_rope: bool = True
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.head_dim = self.hidden_dim // self.num_heads
        self.attn_norm = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="attn_norm"
        )
        self.qkv_proj = nn.Dense(
            features=3 * self.hidden_dim,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="qkv_proj",
        )
        self.out_proj = nn.Dense(
            features=self.hidden_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )
        self.ffn_norm = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="ffn_norm"
        )
        self.ffn_in = nn.Dense(
            features=self.d_ff,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn_in",
        )
        self.ffn_out = nn.Dense(
            features=self.hidden_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="ffn_out",
        )
        self.drop = nn.Dropout(rate=self.dropout_rate)

    def __call__(
        self,
        x: Float[Array, "batch time hidden_dim"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time hidden_dim"]:
        batch, seq_len, _ = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv_proj(h).reshape((batch, seq_len, 3, self.num_heads, self.head_dim))
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if self.use_rope:
            positions = jnp.arange(seq_len, dtype=jnp.float32)
            q = _apply_rope_at_positions(q, positions)
            k = _apply_rope_at_positions(k, positions)

        scale = jnp.asarray(1.0 / (self.head_dim**0.5), dtype=jnp.float32)
        scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale

        all_valid = jnp.ones((batch, seq_len), dtype=jnp.bool_)
        mask = build_attention_mask(
            padding_mask=all_valid,
            causal=True,
            left_context=self.left_context,
        )
        scores = jnp.where(mask, scores, jnp.array(-1e9, dtype=jnp.float32))
        attn = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
        attn = self.drop(attn, deterministic=deterministic)

        ctx = jnp.einsum("bhts,bshd->bthd", attn, v).reshape((batch, seq_len, self.hidden_dim))
        x = x + self.drop(self.out_proj(ctx), deterministic=deterministic)

        f = self.ffn_norm(x)
        f = self.drop(nn.gelu(self.ffn_in(f)), deterministic=deterministic)
        f = self.drop(self.ffn_out(f), deterministic=deterministic)
        return x + f

    def step(
        self,
        x_t: Float[Array, "batch hidden_dim"],
        k_cache: Float[Array, "batch cache_len heads head_dim"],
        v_cache: Float[Array, "batch cache_len heads head_dim"],
        step_idx: Int[Array, ""],
        deterministic: bool = True,
    ) -> tuple[
        Float[Array, "batch hidden_dim"],
        Float[Array, "batch cache_len heads head_dim"],
        Float[Array, "batch cache_len heads head_dim"],
    ]:
        batch = x_t.shape[0]
        h = self.attn_norm(x_t)
        qkv = self.qkv_proj(h).reshape((batch, 1, 3, self.num_heads, self.head_dim))
        q_t, k_t, v_t = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if self.use_rope:
            pos_arr = step_idx.astype(jnp.float32)[None]
            q_t = _apply_rope_at_positions(q_t, pos_arr)
            k_t = _apply_rope_at_positions(k_t, pos_arr)

        if self.left_context > 0:
            k_win = jnp.concatenate([k_cache, k_t], axis=1)  # (B, L+1, H, D)
            v_win = jnp.concatenate([v_cache, v_t], axis=1)
            new_k_cache = k_win[:, 1:, :, :]
            new_v_cache = v_win[:, 1:, :, :]
        else:
            k_win = k_t
            v_win = v_t
            new_k_cache = k_cache
            new_v_cache = v_cache

        scale = jnp.asarray(1.0 / (self.head_dim**0.5), dtype=jnp.float32)
        scores = (
            jnp.einsum("bhd,bshd->bhs", q_t[:, 0], k_win, preferred_element_type=jnp.float32)
            * scale
        )
        offsets = jnp.arange(-self.left_context, 1, dtype=jnp.int32)
        valid = (step_idx + offsets) >= 0  # (L+1,)
        scores = jnp.where(valid[None, None, :], scores, jnp.array(-1e9, dtype=jnp.float32))
        attn = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
        attn = self.drop(attn, deterministic=deterministic)

        ctx = jnp.einsum("bhs,bshd->bhd", attn, v_win).reshape((batch, self.hidden_dim))
        x_t = x_t + self.drop(self.out_proj(ctx), deterministic=deterministic)

        f = self.ffn_norm(x_t)
        f = self.drop(nn.gelu(self.ffn_in(f)), deterministic=deterministic)
        f = self.drop(self.ffn_out(f), deterministic=deterministic)
        return x_t + f, new_k_cache, new_v_cache


class LocalTransformerPredictionNetwork(nn.Module):
    """Causal local-window Transformer prediction network with O(L) sliding KV-cache.

    Satisfies :class:`jax_tdt.protocols.PredictionNetworkProtocol`. Runs 100%
    parallel across the label sequence during training (no sequential scan),
    while maintaining exact equivalence with incremental fixed-size KV-cache
    stepping (``init_state`` / ``step``) during decoding.
    """

    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 1
    d_ff: int = 512
    left_context: int = 8
    dropout_rate: float = 0.1
    blank_id: int = 0
    use_rope: bool = True
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.left_context < 0:
            raise ValueError(f"left_context must be >= 0, got {self.left_context}")
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_embed",
        )
        self.in_proj = (
            nn.Dense(
                features=self.hidden_dim,
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="in_proj",
            )
            if self.embed_dim != self.hidden_dim
            else None
        )
        self.drop = nn.Dropout(rate=self.dropout_rate)
        self.layers = [
            _LocalTransformerPredBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                d_ff=self.d_ff,
                left_context=self.left_context,
                dropout_rate=self.dropout_rate,
                use_rope=self.use_rope,
                dtype=self.dtype,
                name=f"layer_{i}",
            )
            for i in range(self.num_layers)
        ]
        self.final_norm = nn.LayerNorm(
            dtype=self.dtype, param_dtype=jnp.float32, name="final_norm"
        )

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        batch = targets.shape[0]
        bos = jnp.full((batch, 1), self.blank_id, dtype=targets.dtype)
        seq = jnp.concatenate([bos, targets], axis=1)  # (B, U + 1)

        h = self.embedding(seq)
        if self.in_proj is not None:
            h = self.in_proj(h)
        h = self.drop(h, deterministic=deterministic)

        for layer in self.layers:
            h = layer(h, deterministic=deterministic)

        return self.final_norm(h)

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        head_dim = self.hidden_dim // self.num_heads
        zeros = jnp.zeros(
            (batch_size, self.left_context, self.num_heads, head_dim),
            dtype=self.dtype,
        )
        init_caches = tuple((zeros, zeros) for _ in range(self.num_layers))
        zero_state: PyTree = (jnp.int32(0), init_caches)
        bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
        return self.step(bos, zero_state, deterministic=True)

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        step_idx, caches = state  # type: ignore[misc]
        h = self.embedding(token)
        if self.in_proj is not None:
            h = self.in_proj(h)
        h = self.drop(h, deterministic=deterministic)

        new_caches: list[tuple[Array, Array]] = []
        for layer, (k_cache, v_cache) in zip(self.layers, caches):
            h, next_k, next_v = layer.step(
                h, k_cache, v_cache, step_idx, deterministic=deterministic
            )
            new_caches.append((next_k, next_v))

        out = self.final_norm(h)
        next_state: PyTree = (step_idx + jnp.int32(1), tuple(new_caches))
        return out, next_state


class V2EmbeddingPredictionNetwork(nn.Module):
    """Multi-head position-weighted finite-context embedding predictor (Botros et al., 2021).

    Implements Google's "Tied & Reduced" (V2) RNN-T prediction network architecture:
    embeds the last ``context_size`` (default ``N = 2``) non-blank tokens, computes
    per-head dot-product weights between each slot's token embedding and a learned
    position vector (no recurrence, no cross-token attention), averages over the
    ``N`` history slots, and applies a linear projection + LayerNorm + Swish.

    Satisfies :class:`jax_tdt.protocols.PredictionNetworkProtocol` with an O(1)
    rolling ``(batch, context_size)`` token-ID ring buffer as decoder state.
    """

    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 256
    context_size: int = 2
    num_heads: int = 4
    dropout_rate: float = 0.1
    blank_id: int = 0
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.context_size < 1:
            raise ValueError(f"context_size must be >= 1, got {self.context_size}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim={self.embed_dim} must be divisible by num_heads={self.num_heads}"
            )
        head_dim = self.embed_dim // self.num_heads
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_embed",
        )
        # Learnable position vectors P of shape (context_size, num_heads, head_dim)
        self.pos_vectors = self.param(
            "pos_vectors",
            nn.initializers.normal(stddev=head_dim**-0.5),
            (self.context_size, self.num_heads, head_dim),
            jnp.float32,
        )
        self.drop = nn.Dropout(rate=self.dropout_rate)
        self.out_proj = nn.Dense(
            features=self.hidden_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )
        self.norm = nn.LayerNorm(
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="norm",
        )

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def _pool_windows(
        self,
        windows: Array,
        deterministic: bool = True,
    ) -> Array:
        """Apply multi-head position-weighted pooling to embedded windows (..., N, E)."""
        head_dim = self.embed_dim // self.num_heads
        emb = self.drop(windows, deterministic=deterministic)
        # Split embedding dim into (..., N, H, D)
        emb_h = emb.reshape((*emb.shape[:-1], self.num_heads, head_dim))
        pos = self.pos_vectors.astype(emb_h.dtype)  # (N, H, D)
        # Per-head content-by-position scalar weights: (..., N, H)
        scale = jnp.asarray(head_dim**-0.5, dtype=emb_h.dtype)
        weights = jnp.sum(emb_h * pos, axis=-1) * scale  # (..., N, H)
        # Weighted average over the N history slots -> (..., H, D) -> (..., E)
        pooled = jnp.mean(weights[..., None] * emb_h, axis=-3)
        pooled = pooled.reshape((*emb.shape[:-2], self.embed_dim))
        return nn.silu(self.norm(self.out_proj(pooled)))

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        """Compute V2 embedding predictor outputs for all u = 0 .. U in parallel."""
        batch, target_len = targets.shape
        prefix = jnp.full((batch, self.context_size), self.blank_id, dtype=targets.dtype)
        padded = jnp.concatenate([prefix, targets], axis=1)  # (B, U + N)
        embedded = self.embedding(padded)  # (B, U + N, E)

        # Stack sliding windows of length N along axis=2 -> (B, U + 1, N, E)
        windows = jnp.stack(
            [
                embedded[:, offset : offset + target_len + 1, :]
                for offset in range(self.context_size)
            ],
            axis=2,
        )
        return self._pool_windows(windows, deterministic=deterministic)

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Initialize N-token rolling context window with blank_id."""
        context = jnp.full((batch_size, self.context_size), self.blank_id, dtype=jnp.int32)
        emb = self.embedding(context)  # (B, N, E)
        pred_vec = self._pool_windows(emb, deterministic=True)
        return pred_vec, context

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Shift the rolling N-token window by one emitted token in O(1)."""
        prev_context: Int[Array, "batch context"] = state  # type: ignore[assignment]
        if self.context_size == 1:
            new_context = token[:, None]
        else:
            new_context = jnp.concatenate([prev_context[:, 1:], token[:, None]], axis=1)
        emb = self.embedding(new_context)  # (B, N, E)
        pred_vec = self._pool_windows(emb, deterministic=deterministic)
        return pred_vec, new_context
