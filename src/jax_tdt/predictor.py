"""Prediction Networks (Stateless, V2 Multi-Head Embedding, LSTM, Local-Attn Transformer) in Flax Linen.

All classes implement :class:`jax_tdt.protocols.PredictionNetworkProtocol` with exact
equivalence between parallel training (``__call__``) and step-by-step decoding
(``init_state`` / ``step``).
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_tdt.encoder import build_attention_mask
from jax_tdt.rope import apply_rope
from jax_tdt.types import Array, Float, Int, PyTree, typechecked


# ---------------------------------------------------------------------------
# Shared layer & context-window helpers (preserve float32 master weights)
# ---------------------------------------------------------------------------


def _embed(vocab_size: int, features: int, dtype: Any, name: str = "token_embed") -> nn.Embed:
    return nn.Embed(
        num_embeddings=vocab_size,
        features=features,
        dtype=dtype,
        param_dtype=jnp.float32,
        name=name,
    )


def _dense(features: int, dtype: Any, name: str, use_bias: bool = True) -> nn.Dense:
    return nn.Dense(
        features=features, use_bias=use_bias, dtype=dtype, param_dtype=jnp.float32, name=name
    )


def _norm(dtype: Any, name: str) -> nn.LayerNorm:
    return nn.LayerNorm(dtype=dtype, param_dtype=jnp.float32, name=name)


def _embed_sliding_windows(
    embedding: nn.Embed,
    targets: Int[Array, "batch target"],
    context_size: int,
    blank_id: int,
) -> Array:
    """Left-pad ``targets`` with ``context_size`` blanks and return ``(B, U+1, N, E)`` windows."""
    batch, target_len = targets.shape
    prefix = jnp.full((batch, context_size), blank_id, dtype=targets.dtype)
    embedded = embedding(jnp.concatenate([prefix, targets], axis=1))  # (B, U + N, E)
    return jnp.stack(
        [embedded[:, i : i + target_len + 1, :] for i in range(context_size)],
        axis=2,
    )


def _shift_context(prev_context: Array, token: Array, context_size: int) -> Array:
    """Push ``token`` onto the right of a ``(B, N)`` rolling context window."""
    if context_size == 1:
        return token[:, None]
    return jnp.concatenate([prev_context[:, 1:], token[:, None]], axis=1)


# ---------------------------------------------------------------------------
# Stateless & V2 Multi-Head finite-context predictors
# ---------------------------------------------------------------------------


class StatelessPredictionNetwork(nn.Module):
    """Embedding-only finite-context (N-gram concatenation) prediction network."""

    vocab_size: int
    embed_dim: int = 64
    context_size: int = 2
    blank_id: int = 0
    dtype: Any = jnp.float32

    def setup(self) -> None:
        if self.context_size < 1:
            raise ValueError(f"context_size must be >= 1, got {self.context_size}")
        self.embedding = _embed(self.vocab_size, self.embed_dim, self.dtype)

    @property
    def output_dim(self) -> int:
        return self.embed_dim * self.context_size

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        del deterministic
        windows = _embed_sliding_windows(self.embedding, targets, self.context_size, self.blank_id)
        batch, u_plus_1 = windows.shape[0], windows.shape[1]
        return windows.reshape((batch, u_plus_1, self.output_dim))

    @typechecked
    def predict_context(
        self,
        context_tokens: Int[Array, "batch context"],
    ) -> Float[Array, "batch pred_dim"]:
        if context_tokens.shape[1] != self.context_size:
            raise ValueError(
                f"Expected context_tokens.shape[1] == {self.context_size}, "
                f"got {context_tokens.shape[1]}"
            )
        return self.embedding(context_tokens).reshape((context_tokens.shape[0], self.output_dim))

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        context = jnp.full((batch_size, self.context_size), self.blank_id, dtype=jnp.int32)
        return self.predict_context(context), context

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        del deterministic
        prev_context: Int[Array, "batch context"] = state  # type: ignore[assignment]
        new_context = _shift_context(prev_context, token, self.context_size)
        return self.predict_context(new_context), new_context


class V2EmbeddingPredictionNetwork(nn.Module):
    """Multi-head position-weighted finite-context embedding predictor (Botros et al., 2021)."""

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
        self.embedding = _embed(self.vocab_size, self.embed_dim, self.dtype)
        self.pos_vectors = self.param(
            "pos_vectors",
            nn.initializers.normal(stddev=head_dim**-0.5),
            (self.context_size, self.num_heads, head_dim),
            jnp.float32,
        )
        self.drop = nn.Dropout(rate=self.dropout_rate)
        self.out_proj = _dense(self.hidden_dim, self.dtype, "out_proj")
        self.norm = _norm(self.dtype, "norm")

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def _pool_windows(self, windows: Array, deterministic: bool = True) -> Array:
        """Multi-head dot-product position pooling over embedded windows ``(..., N, E)``."""
        head_dim = self.embed_dim // self.num_heads
        emb = self.drop(windows, deterministic=deterministic)
        emb_h = emb.reshape((*emb.shape[:-1], self.num_heads, head_dim))
        pos = self.pos_vectors.astype(emb_h.dtype)
        weights = jnp.sum(emb_h * pos, axis=-1) * jnp.asarray(head_dim**-0.5, dtype=emb_h.dtype)
        pooled = jnp.mean(weights[..., None] * emb_h, axis=-3).reshape((*emb.shape[:-2], self.embed_dim))
        return nn.silu(self.norm(self.out_proj(pooled)))

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        windows = _embed_sliding_windows(self.embedding, targets, self.context_size, self.blank_id)
        return self._pool_windows(windows, deterministic=deterministic)

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        context = jnp.full((batch_size, self.context_size), self.blank_id, dtype=jnp.int32)
        return self._pool_windows(self.embedding(context), deterministic=True), context

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        prev_context: Int[Array, "batch context"] = state  # type: ignore[assignment]
        new_context = _shift_context(prev_context, token, self.context_size)
        return self._pool_windows(self.embedding(new_context), deterministic=deterministic), new_context


# ---------------------------------------------------------------------------
# Recurrent (LSTM) & Causal Local-Attention Transformer predictors
# ---------------------------------------------------------------------------


class LSTMPredictionNetwork(nn.Module):
    """Multi-layer LSTM prediction network with exact train/step equivalence."""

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
        self.embedding = _embed(self.vocab_size, self.embed_dim, self.dtype)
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

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        batch = targets.shape[0]
        bos = jnp.full((batch, 1), self.blank_id, dtype=targets.dtype)
        h = self.dropout(self.embedding(jnp.concatenate([bos, targets], axis=1)), deterministic=deterministic)

        for cell in self.cells:
            zeros = jnp.zeros((batch, self.hidden_dim), dtype=h.dtype)
            init_carry = (zeros, zeros)
            if self.is_initializing():
                cell(init_carry, h[:, 0, :])

            _, y_tm = jax.lax.scan(
                lambda carry, x_t, _c=cell: _c(carry, x_t),
                init_carry,
                jnp.swapaxes(h, 0, 1),
            )
            h = self.dropout(jnp.swapaxes(y_tm, 0, 1), deterministic=deterministic)
        return h

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        zeros = jnp.zeros((batch_size, self.hidden_dim), dtype=self.dtype)
        zero_state: PyTree = tuple((zeros, zeros) for _ in range(self.num_layers))
        bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
        return self.step(bos, zero_state, deterministic=True)

    @typechecked
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        carries: tuple[tuple[Array, Array], ...] = state  # type: ignore[assignment]
        h = self.dropout(self.embedding(token), deterministic=deterministic)
        new_carries: list[tuple[Array, Array]] = []
        for cell, carry_i in zip(self.cells, carries):
            next_carry, h = cell(carry_i, h)
            new_carries.append(next_carry)
            h = self.dropout(h, deterministic=deterministic)
        return h, tuple(new_carries)


class _LocalTransformerPredBlock(nn.Module):
    """Single causal local-window Transformer block with O(L) sliding KV-cache stepping."""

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
        self.attn_norm = _norm(self.dtype, "attn_norm")
        self.qkv_proj = _dense(3 * self.hidden_dim, self.dtype, "qkv_proj", use_bias=False)
        self.out_proj = _dense(self.hidden_dim, self.dtype, "out_proj")
        self.ffn_norm = _norm(self.dtype, "ffn_norm")
        self.ffn_in = _dense(self.d_ff, self.dtype, "ffn_in")
        self.ffn_out = _dense(self.hidden_dim, self.dtype, "ffn_out")
        self.drop = nn.Dropout(rate=self.dropout_rate)

    def _ffn(self, x: Array, deterministic: bool) -> Array:
        f = self.drop(nn.gelu(self.ffn_in(self.ffn_norm(x))), deterministic=deterministic)
        return x + self.drop(self.ffn_out(f), deterministic=deterministic)

    def __call__(
        self,
        x: Float[Array, "batch time hidden_dim"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time hidden_dim"]:
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(self.attn_norm(x)).reshape((batch, seq_len, 3, self.num_heads, self.head_dim))
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if self.use_rope:
            q, k = apply_rope(q), apply_rope(k)

        scale = jnp.asarray(self.head_dim**-0.5, dtype=jnp.float32)
        scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale
        mask = build_attention_mask(
            jnp.ones((batch, seq_len), dtype=jnp.bool_), causal=True, left_context=self.left_context
        )
        scores = jnp.where(mask, scores, jnp.asarray(-1e9, dtype=jnp.float32))
        attn = self.drop(jax.nn.softmax(scores, axis=-1).astype(self.dtype), deterministic=deterministic)
        ctx = jnp.einsum("bhts,bshd->bthd", attn, v).reshape((batch, seq_len, self.hidden_dim))
        return self._ffn(x + self.drop(self.out_proj(ctx), deterministic=deterministic), deterministic)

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
        qkv = self.qkv_proj(self.attn_norm(x_t)).reshape((batch, 1, 3, self.num_heads, self.head_dim))
        q_t, k_t, v_t = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if self.use_rope:
            pos = step_idx.astype(jnp.float32)[None]
            q_t, k_t = apply_rope(q_t, pos), apply_rope(k_t, pos)

        if self.left_context > 0:
            k_win, v_win = jnp.concatenate([k_cache, k_t], axis=1), jnp.concatenate([v_cache, v_t], axis=1)
            new_k_cache, new_v_cache = k_win[:, 1:], v_win[:, 1:]
        else:
            k_win, v_win, new_k_cache, new_v_cache = k_t, v_t, k_cache, v_cache

        scale = jnp.asarray(self.head_dim**-0.5, dtype=jnp.float32)
        scores = jnp.einsum("bhd,bshd->bhs", q_t[:, 0], k_win, preferred_element_type=jnp.float32) * scale
        valid = (step_idx + jnp.arange(-self.left_context, 1, dtype=jnp.int32)) >= 0
        scores = jnp.where(valid[None, None, :], scores, jnp.asarray(-1e9, dtype=jnp.float32))
        attn = self.drop(jax.nn.softmax(scores, axis=-1).astype(self.dtype), deterministic=deterministic)
        ctx = jnp.einsum("bhs,bshd->bhd", attn, v_win).reshape((batch, self.hidden_dim))
        out = self._ffn(x_t + self.drop(self.out_proj(ctx), deterministic=deterministic), deterministic)
        return out, new_k_cache, new_v_cache


class LocalTransformerPredictionNetwork(nn.Module):
    """Causal local-window Transformer prediction network with O(L) sliding KV-cache."""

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
        self.embedding = _embed(self.vocab_size, self.embed_dim, self.dtype)
        self.in_proj = (
            _dense(self.hidden_dim, self.dtype, "in_proj")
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
        self.final_norm = _norm(self.dtype, "final_norm")

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def _embed_in(self, tokens: Array, deterministic: bool) -> Array:
        h = self.embedding(tokens)
        if self.in_proj is not None:
            h = self.in_proj(h)
        return self.drop(h, deterministic=deterministic)

    @typechecked
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        bos = jnp.full((targets.shape[0], 1), self.blank_id, dtype=targets.dtype)
        h = self._embed_in(jnp.concatenate([bos, targets], axis=1), deterministic)
        for layer in self.layers:
            h = layer(h, deterministic=deterministic)
        return self.final_norm(h)

    @typechecked
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        head_dim = self.hidden_dim // self.num_heads
        zeros = jnp.zeros((batch_size, self.left_context, self.num_heads, head_dim), dtype=self.dtype)
        zero_state: PyTree = (jnp.int32(0), tuple((zeros, zeros) for _ in range(self.num_layers)))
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
        h = self._embed_in(token, deterministic)
        new_caches: list[tuple[Array, Array]] = []
        for layer, (k_cache, v_cache) in zip(self.layers, caches):
            h, next_k, next_v = layer.step(h, k_cache, v_cache, step_idx, deterministic=deterministic)
            new_caches.append((next_k, next_v))
        return self.final_norm(h), (step_idx + jnp.int32(1), tuple(new_caches))
