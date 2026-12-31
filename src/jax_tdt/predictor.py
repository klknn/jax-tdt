"""Composition-based Prediction Networks (Windowed Stateless/V2, LSTM, Local Transformer)."""

from __future__ import annotations

import flax.linen as nn
import jax
from jax import typing as jax_typing
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, Int, PyTree
import typeguard

from jax_tdt import layers, rope


class ConcatPooler(nn.Module):
    """Flatten `(..., context_size, embed_dim)` windows by concatenation."""

    context_size: int
    embed_dim: int

    @property
    def output_dim(self) -> int:
        return self.context_size * self.embed_dim

    def __call__(self, windows: Array, deterministic: bool = True) -> Array:
        del deterministic
        return windows.reshape((*windows.shape[:-2], self.output_dim))


class MultiHeadPosPooler(nn.Module):
    """Multi-head position-weighted pooling over N-token windows (Botros et al., 2021)."""

    context_size: int
    embed_dim: int
    hidden_dim: int = 256
    num_heads: int = 4
    dropout_rate: float = 0.1
    dtype: jax_typing.DTypeLike = jnp.float32

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    @nn.compact
    def __call__(self, windows: Array, deterministic: bool = True) -> Array:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim={self.embed_dim} must be divisible by num_heads={self.num_heads}"
            )
        head_dim = self.embed_dim // self.num_heads
        pos = self.param(
            "pos_vectors",
            nn.initializers.normal(stddev=head_dim**-0.5),
            (self.context_size, self.num_heads, head_dim),
            jnp.float32,
        )
        emb = nn.Dropout(rate=self.dropout_rate)(
            windows, deterministic=deterministic
        )
        emb_h = emb.reshape((*emb.shape[:-1], self.num_heads, head_dim))
        weights = jnp.sum(
            emb_h * pos.astype(emb_h.dtype), axis=-1
        ) * jnp.asarray(head_dim**-0.5, dtype=emb_h.dtype)
        pooled = jnp.mean(weights[..., None] * emb_h, axis=-3).reshape(
            (*emb.shape[:-2], self.embed_dim)
        )
        h = nn.Dense(
            self.hidden_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(pooled)
        return nn.silu(
            nn.LayerNorm(
                dtype=self.dtype, param_dtype=jnp.float32, name="norm"
            )(h)
        )


class WindowedPredictionNetwork(nn.Module):
    """Finite-context transducer predictor composing token embeddings and a window pooler."""

    vocab_size: int
    embed_dim: int
    context_size: int
    pooler: nn.Module
    blank_id: int = 0
    dtype: jax_typing.DTypeLike = jnp.float32

    def setup(self) -> None:
        if self.context_size < 1:
            raise ValueError(
                f"context_size must be >= 1, got {self.context_size}"
            )
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_embed",
        )

    @property
    def output_dim(self) -> int:
        return int(self.pooler.output_dim)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        batch, target_len = targets.shape
        prefix = jnp.full(
            (batch, self.context_size), self.blank_id, dtype=targets.dtype
        )
        embedded = self.embedding(jnp.concatenate([prefix, targets], axis=1))
        windows = jnp.stack(
            [
                embedded[:, i : i + target_len + 1, :]
                for i in range(self.context_size)
            ],
            axis=2,
        )
        return self.pooler(windows, deterministic=deterministic)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def predict_context(
        self,
        context_tokens: Int[Array, "batch context"],
        deterministic: bool = True,
    ) -> Float[Array, "batch pred_dim"]:
        if context_tokens.shape[1] != self.context_size:
            raise ValueError(
                f"Expected context_tokens.shape[1] == {self.context_size}, "
                f"got {context_tokens.shape[1]}"
            )
        return self.pooler(
            self.embedding(context_tokens), deterministic=deterministic
        )

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        context = jnp.full(
            (batch_size, self.context_size), self.blank_id, dtype=jnp.int32
        )
        return self.predict_context(context, deterministic=True), context

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        prev_context: Int[Array, "batch context"] = state  # type: ignore[assignment]
        new_context = (
            token[:, None]
            if self.context_size == 1
            else jnp.concatenate([prev_context[:, 1:], token[:, None]], axis=1)
        )
        return self.predict_context(
            new_context, deterministic=deterministic
        ), new_context


def build_stateless_predictor(
    vocab_size: int,
    embed_dim: int = 64,
    context_size: int = 2,
    blank_id: int = 0,
    dtype: jax_typing.DTypeLike = jnp.float32,
) -> WindowedPredictionNetwork:
    """Compose an embedding-concatenation stateless prediction network."""
    return WindowedPredictionNetwork(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        context_size=context_size,
        pooler=ConcatPooler(context_size=context_size, embed_dim=embed_dim),
        blank_id=blank_id,
        dtype=dtype,
    )


def build_v2_embed_predictor(
    vocab_size: int,
    embed_dim: int = 128,
    hidden_dim: int = 256,
    context_size: int = 2,
    num_heads: int = 4,
    dropout_rate: float = 0.1,
    blank_id: int = 0,
    dtype: jax_typing.DTypeLike = jnp.float32,
) -> WindowedPredictionNetwork:
    """Compose Google's V2 multi-head position-weighted embedding predictor."""
    return WindowedPredictionNetwork(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        context_size=context_size,
        pooler=MultiHeadPosPooler(
            context_size=context_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            dtype=dtype,
        ),
        blank_id=blank_id,
        dtype=dtype,
    )


class LSTMPredictionNetwork(nn.Module):
    """Multi-layer LSTM prediction network with exact train/step equivalence."""

    vocab_size: int
    embed_dim: int = 128
    hidden_dim: int = 320
    num_layers: int = 2
    dropout_rate: float = 0.1
    blank_id: int = 0
    dtype: jax_typing.DTypeLike = jnp.float32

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

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        batch = targets.shape[0]
        bos = jnp.full((batch, 1), self.blank_id, dtype=targets.dtype)
        h = self.dropout(
            self.embedding(jnp.concatenate([bos, targets], axis=1)),
            deterministic=deterministic,
        )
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
            h = self.dropout(
                jnp.swapaxes(y_tm, 0, 1), deterministic=deterministic
            )
        return h

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        zeros = jnp.zeros((batch_size, self.hidden_dim), dtype=self.dtype)
        zero_state: PyTree = tuple(
            (zeros, zeros) for _ in range(self.num_layers)
        )
        bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
        return self.step(bos, zero_state, deterministic=True)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        carries: tuple[tuple[Array, Array], ...] = state  # type: ignore[assignment]
        h = self.dropout(self.embedding(token), deterministic=deterministic)
        new_carries: list[tuple[Array, Array]] = []
        for cell, carry_i in zip(self.cells, carries, strict=True):
            next_carry, h = cell(carry_i, h)
            new_carries.append(next_carry)
            h = self.dropout(h, deterministic=deterministic)
        return h, tuple(new_carries)


class _LocalTransformerPredBlock(nn.Module):
    """Causal local-window Transformer block composing KV-cache attention and `FeedForward`."""

    hidden_dim: int
    num_heads: int
    d_ff: int
    left_context: int
    dropout_rate: float = 0.1
    use_rope: bool = True
    dtype: jax_typing.DTypeLike = jnp.float32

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
            3 * self.hidden_dim,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="qkv_proj",
        )
        self.out_proj = nn.Dense(
            self.hidden_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )
        self.drop = nn.Dropout(rate=self.dropout_rate)
        self.ffn = layers.FeedForward(
            d_model=self.hidden_dim,
            d_ff=self.d_ff,
            activation="gelu",
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
            name="ffn",
        )

    def __call__(
        self,
        x: Float[Array, "batch time hidden_dim"],
        deterministic: bool = True,
    ) -> Float[Array, "batch time hidden_dim"]:
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(self.attn_norm(x)).reshape(
            (batch, seq_len, 3, self.num_heads, self.head_dim)
        )
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.use_rope:
            q, k = rope.apply_rope(q), rope.apply_rope(k)

        scale = jnp.asarray(self.head_dim**-0.5, dtype=jnp.float32)
        scores = (
            jnp.einsum(
                "bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32
            )
            * scale
        )
        mask = layers.build_attention_mask(
            jnp.ones((batch, seq_len), dtype=jnp.bool_),
            causal=True,
            left_context=self.left_context,
        )
        scores = jnp.where(mask, scores, jnp.asarray(-1e9, dtype=jnp.float32))
        attn = self.drop(
            jax.nn.softmax(scores, axis=-1).astype(self.dtype),
            deterministic=deterministic,
        )
        ctx = jnp.einsum("bhts,bshd->bthd", attn, v).reshape(
            (batch, seq_len, self.hidden_dim)
        )
        x = x + self.drop(self.out_proj(ctx), deterministic=deterministic)
        return x + self.ffn(x, deterministic=deterministic)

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
        qkv = self.qkv_proj(self.attn_norm(x_t)).reshape(
            (batch, 1, 3, self.num_heads, self.head_dim)
        )
        q_t, k_t, v_t = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.use_rope:
            pos = step_idx.astype(jnp.float32)[None]
            q_t, k_t = rope.apply_rope(q_t, pos), rope.apply_rope(k_t, pos)

        if self.left_context > 0:
            k_win = jnp.concatenate([k_cache, k_t], axis=1)
            v_win = jnp.concatenate([v_cache, v_t], axis=1)
            new_k_cache, new_v_cache = k_win[:, 1:], v_win[:, 1:]
        else:
            k_win, v_win, new_k_cache, new_v_cache = k_t, v_t, k_cache, v_cache

        scale = jnp.asarray(self.head_dim**-0.5, dtype=jnp.float32)
        scores = (
            jnp.einsum(
                "bhd,bshd->bhs",
                q_t[:, 0],
                k_win,
                preferred_element_type=jnp.float32,
            )
            * scale
        )
        valid = (
            step_idx + jnp.arange(-self.left_context, 1, dtype=jnp.int32)
        ) >= 0
        scores = jnp.where(
            valid[None, None, :], scores, jnp.asarray(-1e9, dtype=jnp.float32)
        )
        attn = self.drop(
            jax.nn.softmax(scores, axis=-1).astype(self.dtype),
            deterministic=deterministic,
        )
        ctx = jnp.einsum("bhs,bshd->bhd", attn, v_win).reshape(
            (batch, self.hidden_dim)
        )
        x_t = x_t + self.drop(self.out_proj(ctx), deterministic=deterministic)
        return (
            x_t + self.ffn(x_t, deterministic=deterministic),
            new_k_cache,
            new_v_cache,
        )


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
    dtype: jax_typing.DTypeLike = jnp.float32

    def setup(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.left_context < 0:
            raise ValueError(
                f"left_context must be >= 0, got {self.left_context}"
            )
        self.embedding = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="token_embed",
        )
        self.in_proj = (
            nn.Dense(
                self.hidden_dim,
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

    def _embed_in(self, tokens: Array, deterministic: bool) -> Array:
        h = self.embedding(tokens)
        if self.in_proj is not None:
            h = self.in_proj(h)
        return self.drop(h, deterministic=deterministic)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        bos = jnp.full(
            (targets.shape[0], 1), self.blank_id, dtype=targets.dtype
        )
        h = self._embed_in(
            jnp.concatenate([bos, targets], axis=1), deterministic
        )
        for layer in self.layers:
            h = layer(h, deterministic=deterministic)
        return self.final_norm(h)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        head_dim = self.hidden_dim // self.num_heads
        zeros = jnp.zeros(
            (batch_size, self.left_context, self.num_heads, head_dim),
            dtype=self.dtype,
        )
        zero_state: PyTree = (
            jnp.int32(0),
            tuple((zeros, zeros) for _ in range(self.num_layers)),
        )
        bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
        return self.step(bos, zero_state, deterministic=True)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        step_idx, caches = state  # type: ignore[misc]
        h = self._embed_in(token, deterministic)
        new_caches: list[tuple[Array, Array]] = []
        for layer, (k_cache, v_cache) in zip(self.layers, caches, strict=True):
            h, next_k, next_v = layer.step(
                h, k_cache, v_cache, step_idx, deterministic=deterministic
            )
            new_caches.append((next_k, next_v))
        return self.final_norm(h), (step_idx + jnp.int32(1), tuple(new_caches))
