"""Greedy and Beam Search decoders for Token-and-Duration Transducer (TDT).

Provides both:
- Protocol-agnostic Python decoders (:func:`tdt_greedy_decode`, :func:`tdt_beam_search`)
  that work with any :class:`TDTDecodeFns` callback bundle.
- On-device compiled JAX decoders (:func:`make_jit_greedy_decoder`,
  :func:`make_jit_beam_decoder`) built with ``jax.lax.while_loop``, ``jax.lax.scan``,
  PyTree-registered dataclasses, and ``jax.vmap`` batching.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import time
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from jax_tdt.loss import hat_token_log_probs
from jax_tdt.model import TDTModel
from jaxtyping import Array, Bool, Float, Int, PyTree, UInt, jaxtyped
from typeguard import typechecked

_NEG_INF = -jnp.inf
_HASH_P1 = np.uint32(1000003)
_HASH_P2 = np.uint32(2654435761)


@dataclass(frozen=True)
class BeamHypothesis:
    """Single hypothesis produced by Python TDT beam search."""

    tokens: tuple[int, ...]
    score: float


@dataclass(frozen=True)
class DecodeResult:
    """Decoding result with TDT frame-skipping diagnostics."""

    tokens: tuple[int, ...]
    score: float
    num_steps: int
    enc_frames: int
    duration_counts: dict[int, int]


@dataclass(frozen=True)
class TDTDecodeFns:
    """Protocol-agnostic step callbacks used by greedy and beam TDT decoders."""

    init_pred_state: Callable[[], tuple[Float[Array, "pred_dim"], PyTree]]
    pred_step: Callable[
        [Int[Array, ""], PyTree],
        tuple[Float[Array, "pred_dim"], PyTree],
    ]
    join_log_probs: Callable[
        [Float[Array, "enc_dim"], Float[Array, "batch pred_dim"]],
        tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]],
    ]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _GreedyCarry:
    """Loop state carried across ``jax.lax.while_loop`` in on-device greedy TDT decoding."""

    t: Int[Array, ""]
    symbols_at_frame: Int[Array, ""]
    pred_vec: Float[Array, "pred_dim"]
    pred_state: PyTree
    tokens: Int[Array, "max_len"]
    out_len: Int[Array, ""]
    score: Float[Array, ""]
    num_steps: Int[Array, ""]
    dur_counts: Int[Array, "num_durations"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GreedyOutput:
    """On-device greedy decode output (single utterance or ``vmap``-batched)."""

    tokens: Int[Array, "*batch max_len"]
    lengths: Int[Array, "*batch"]
    scores: Float[Array, "*batch"]
    num_steps: Int[Array, "*batch"]
    dur_counts: Int[Array, "*batch num_durations"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _BeamBucket:
    """Candidate hypothesis set at one frame with 64-bit rolling prefix hashes."""

    scores: Float[Array, "n"]
    tokens: Int[Array, "n max_len"]
    lengths: Int[Array, "n"]
    hash1: UInt[Array, "n"]
    hash2: UInt[Array, "n"]
    pred_vecs: Float[Array, "n pred_dim"]
    pred_states: PyTree


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _BeamSymCarry:
    """Inner ``jax.lax.scan`` carry over ``max_symbols_per_step`` within one frame."""

    active: _BeamBucket
    future: tuple[_BeamBucket, ...]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BeamOutput:
    """Top-K beam search hypotheses sorted best-first (single utterance or ``vmap``-batched)."""

    tokens: Int[Array, "*batch beam max_len"]
    lengths: Int[Array, "*batch beam"]
    scores: Float[Array, "*batch beam"]


def _logaddexp_scalar(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    m = a if a >= b else b
    return float(m + np.log1p(np.exp(-abs(a - b))))


def _merge_hyp(
    bucket: dict[tuple[int, ...], float],
    tokens: tuple[int, ...],
    score: float,
) -> None:
    prev = bucket.get(tokens)
    bucket[tokens] = score if prev is None else _logaddexp_scalar(prev, score)


@jaxtyped(typechecker=typechecked)
def _safe_logsumexp(vals: Float[Array, "n m"]) -> Float[Array, "n"]:
    """Row-wise numerically stable logsumexp returning ``-inf`` for all-``-inf`` rows."""
    m = jnp.max(vals, axis=-1, keepdims=True)
    all_neginf = jnp.isneginf(m)
    safe_m = jnp.where(all_neginf, jnp.float32(0.0), m)
    out = safe_m + jnp.log(jnp.sum(jnp.exp(vals - safe_m), axis=-1, keepdims=True))
    return jnp.squeeze(jnp.where(all_neginf, _NEG_INF, out), axis=-1)


def _make_raw_step_fns(model: TDTModel, params: PyTree) -> TDTDecodeFns:
    """Build pure (non-jitted) single-step callbacks suitable for ``lax.scan`` / ``while_loop``."""
    params_map = cast(Mapping[str, Any], params)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    pred_params = params_map["predictor"]
    join_params = params_map["joiner"]

    def _init_pred_state() -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, state_b = cast(
            tuple[Float[Array, "1 pred_dim"], PyTree],
            pred_mod.apply({"params": pred_params}, 1, method="init_state"),
        )
        return pred_vec_b[0], state_b

    def _pred_step(
        token: Int[Array, ""],
        state: PyTree,
    ) -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, next_state_b = cast(
            tuple[Float[Array, "1 pred_dim"], PyTree],
            pred_mod.apply(
                {"params": pred_params},
                token[None],
                state,
                deterministic=True,
                method="step",
            ),
        )
        return pred_vec_b[0], next_state_b

    def _join_log_probs(
        enc_frame: Float[Array, "enc_dim"],
        pred_vecs: Float[Array, "batch pred_dim"],
    ) -> tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]]:
        batch = pred_vecs.shape[0]
        enc_tiled = jnp.broadcast_to(enc_frame[None, :], (batch, enc_frame.shape[0]))
        tok_logits, dur_logits = cast(
            tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]],
            join_mod.apply({"params": join_params}, enc_tiled, pred_vecs, method="join_step"),
        )
        tok_lp = (
            hat_token_log_probs(tok_logits, blank_id=model.blank_id)
            if model.hat
            else jax.nn.log_softmax(tok_logits.astype(jnp.float32), axis=-1)
        )
        return tok_lp, jax.nn.log_softmax(dur_logits.astype(jnp.float32), axis=-1)

    return TDTDecodeFns(
        init_pred_state=_init_pred_state,
        pred_step=_pred_step,
        join_log_probs=_join_log_probs,
    )


def make_decode_fns(model: TDTModel, params: PyTree) -> TDTDecodeFns:
    """Build JIT-compiled step callbacks for Python-loop greedy/beam decoders."""
    raw = _make_raw_step_fns(model, params)
    return TDTDecodeFns(
        init_pred_state=jax.jit(raw.init_pred_state),
        pred_step=jax.jit(jaxtyped(typechecker=typechecked)(raw.pred_step)),
        join_log_probs=jax.jit(jaxtyped(typechecker=typechecked)(raw.join_log_probs)),
    )


def make_jit_greedy_decoder(
    model: TDTModel,
    params: PyTree,
    *,
    max_symbols_per_step: int = 10,
    max_output_len: int = 512,
) -> Callable[[Float[Array, "batch time enc_dim"], Int[Array, "batch"]], GreedyOutput]:
    """Build a ``vmap``-batched, on-device ``jax.lax.while_loop`` TDT greedy decoder."""
    raw = _make_raw_step_fns(model, params)
    blank_id = model.blank_id
    dur_arr: Int[Array, "num_durations"] = jnp.asarray(model.durations, dtype=jnp.int32)
    pos_mask: Bool[Array, "num_durations"] = dur_arr > 0
    num_durs = len(model.durations)

    @jaxtyped(typechecker=typechecked)
    def _decode_one(
        enc_out: Float[Array, "time enc_dim"],
        enc_len: Int[Array, ""],
    ) -> GreedyOutput:
        init_vec, init_state = raw.init_pred_state()
        init_carry = _GreedyCarry(
            t=jnp.int32(0),
            symbols_at_frame=jnp.int32(0),
            pred_vec=init_vec,
            pred_state=init_state,
            tokens=jnp.full((max_output_len,), blank_id, dtype=jnp.int32),
            out_len=jnp.int32(0),
            score=jnp.float32(0.0),
            num_steps=jnp.int32(0),
            dur_counts=jnp.zeros((num_durs,), dtype=jnp.int32),
        )

        @jaxtyped(typechecker=typechecked)
        def cond_fn(carry: _GreedyCarry) -> Bool[Array, ""]:
            return carry.t < enc_len

        @jaxtyped(typechecker=typechecked)
        def body_fn(carry: _GreedyCarry) -> _GreedyCarry:
            tok_lp_b, dur_lp_b = raw.join_log_probs(enc_out[carry.t], carry.pred_vec[None, :])
            tok_lp, dur_lp = tok_lp_b[0], dur_lp_b[0]

            tok_id = jnp.argmax(tok_lp).astype(jnp.int32)
            is_blank = tok_id == blank_id

            best_pos_k = jnp.argmax(jnp.where(pos_mask, dur_lp, _NEG_INF)).astype(jnp.int32)
            best_any_k = jnp.argmax(dur_lp).astype(jnp.int32)
            chosen_k = jnp.where(is_blank, best_pos_k, best_any_k)
            dur = dur_arr[chosen_k]

            new_pvec, new_pstate = jax.lax.cond(
                is_blank,
                lambda _: (carry.pred_vec, carry.pred_state),
                lambda _: raw.pred_step(tok_id, carry.pred_state),
                operand=None,
            )

            write_pos = jnp.minimum(carry.out_len, max_output_len - 1)
            new_tokens = jnp.where(
                (~is_blank) & (carry.out_len < max_output_len),
                carry.tokens.at[write_pos].set(tok_id),
                carry.tokens,
            )
            new_out_len = jnp.where(
                is_blank, carry.out_len, jnp.minimum(carry.out_len + jnp.int32(1), max_output_len)
            )

            is_d0 = (~is_blank) & (dur == 0)
            hit_cap = is_d0 & ((carry.symbols_at_frame + 1) >= max_symbols_per_step)
            stay = is_d0 & (~hit_cap)
            new_t = jnp.where(stay, carry.t, jnp.where(hit_cap, carry.t + jnp.int32(1), carry.t + dur))
            new_sym = jnp.where(stay, carry.symbols_at_frame + jnp.int32(1), jnp.int32(0))

            return _GreedyCarry(
                t=new_t,
                symbols_at_frame=new_sym,
                pred_vec=new_pvec,
                pred_state=new_pstate,
                tokens=new_tokens,
                out_len=new_out_len,
                score=carry.score + tok_lp[tok_id] + dur_lp[chosen_k],
                num_steps=carry.num_steps + jnp.int32(1),
                dur_counts=carry.dur_counts.at[chosen_k].add(1),
            )

        final = jax.lax.while_loop(cond_fn, body_fn, init_carry)
        return GreedyOutput(
            tokens=final.tokens,
            lengths=final.out_len,
            scores=final.score,
            num_steps=final.num_steps,
            dur_counts=final.dur_counts,
        )

    compiled = jax.jit(jax.vmap(_decode_one, in_axes=(0, 0)))

    @jaxtyped(typechecker=typechecked)
    def decode_batch(
        enc_out: Float[Array, "batch time enc_dim"],
        enc_lens: Int[Array, "batch"],
    ) -> GreedyOutput:
        return cast(GreedyOutput, compiled(enc_out, enc_lens))

    return decode_batch


def make_jit_beam_decoder(
    model: TDTModel,
    params: PyTree,
    *,
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    top_k_tokens: int | None = None,
    length_penalty: float = 0.0,
    max_output_len: int = 256,
) -> Callable[[Float[Array, "batch time enc_dim"], Int[Array, "batch"]], BeamOutput]:
    """Build a ``vmap``-batched, on-device ``jax.lax.scan`` TDT beam search decoder.

    Maintains a ``d_max``-slot future ring buffer of :class:`_BeamBucket`s across
    ``jax.lax.scan`` over encoder frames and merges duplicate prefixes in O(C^2)
    via 64-bit rolling hashes and exact ``logaddexp``.
    """
    raw = _make_raw_step_fns(model, params)
    durations = model.durations
    blank_id = model.blank_id
    vocab_size = model.vocab_size
    d_max = max(durations)
    zero_idx = durations.index(0) if 0 in durations else -1
    pos_durations = tuple((k, d) for k, d in enumerate(durations) if d > 0)
    k_expand = (
        min(vocab_size, top_k_tokens)
        if top_k_tokens is not None
        else min(vocab_size, max(beam_size + 1, 8))
    )
    k_nb = min(vocab_size - 1, k_expand)

    vmap_pred_step = jax.vmap(raw.pred_step, in_axes=(0, 0))
    hash_p1 = jnp.uint32(_HASH_P1)
    hash_p2 = jnp.uint32(_HASH_P2)

    @jaxtyped(typechecker=typechecked)
    def _merge_and_prune(bucket: _BeamBucket) -> _BeamBucket:
        """Merge duplicate prefixes via 64-bit rolling hash ``logaddexp`` and keep top-``beam_size``."""
        c = bucket.scores.shape[0]
        valid = jnp.isfinite(bucket.scores)
        eq = (
            valid[:, None]
            & valid[None, :]
            & (bucket.lengths[:, None] == bucket.lengths[None, :])
            & (bucket.hash1[:, None] == bucket.hash1[None, :])
            & (bucket.hash2[:, None] == bucket.hash2[None, :])
        )
        is_canon = valid & (jnp.argmax(eq, axis=1) == jnp.arange(c))
        group_scores = jnp.where(eq, bucket.scores[None, :], _NEG_INF)
        merged = jnp.where(is_canon, _safe_logsumexp(group_scores), _NEG_INF)

        top_scores, top_idx = jax.lax.top_k(merged, k=beam_size)
        pruned: _BeamBucket = jax.tree_util.tree_map(lambda a: a[top_idx], bucket)
        return replace(pruned, scores=top_scores)

    def _merge_buckets(*buckets: _BeamBucket) -> _BeamBucket:
        combined: _BeamBucket = jax.tree_util.tree_map(
            lambda *xs: jnp.concatenate(xs, axis=0), *buckets
        )
        return _merge_and_prune(combined)

    @jaxtyped(typechecker=typechecked)
    def _decode_one(
        enc_out: Float[Array, "time enc_dim"],
        enc_len: Int[Array, ""],
    ) -> BeamOutput:
        init_vec, init_state = raw.init_pred_state()
        b_pvecs = jnp.broadcast_to(init_vec[None, :], (beam_size, init_vec.shape[0]))
        b_pstates = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[None, ...], (beam_size, *x.shape)), init_state
        )
        empty_bucket = _BeamBucket(
            scores=jnp.full((beam_size,), _NEG_INF, dtype=jnp.float32),
            tokens=jnp.full((beam_size, max_output_len), blank_id, dtype=jnp.int32),
            lengths=jnp.zeros((beam_size,), dtype=jnp.int32),
            hash1=jnp.zeros((beam_size,), dtype=jnp.uint32),
            hash2=jnp.zeros((beam_size,), dtype=jnp.uint32),
            pred_vecs=b_pvecs,
            pred_states=b_pstates,
        )
        init_bucket_0 = replace(empty_bucket, scores=empty_bucket.scores.at[0].set(0.0))
        init_future: tuple[_BeamBucket, ...] = (init_bucket_0,) + (empty_bucket,) * (d_max - 1)

        is_blank_vocab: Bool[Array, "vocab"] = jnp.arange(vocab_size) == blank_id
        t_indices: Int[Array, "time"] = jnp.arange(enc_out.shape[0], dtype=jnp.int32)

        def _time_step(
            future: tuple[_BeamBucket, ...],
            inputs: tuple[Int[Array, ""], Float[Array, "enc_dim"]],
        ) -> tuple[tuple[_BeamBucket, ...], None]:
            t, enc_frame = inputs
            active_frame: Bool[Array, ""] = t < enc_len
            curr_bucket = future[0]
            shifted_future = future[1:] + (empty_bucket,)

            def _sym_step(
                carry: _BeamSymCarry,
                sym_idx: Int[Array, ""],
            ) -> tuple[_BeamSymCarry, None]:
                active = carry.active
                tok_lp, dur_lp = raw.join_log_probs(enc_frame, active.pred_vecs)

                # 1. Expand top-K non-blank tokens (shared predictor step across all durations)
                nb_tok_lp = jnp.where(is_blank_vocab[None, :], _NEG_INF, tok_lp)
                top_lp, top_ids = jax.lax.top_k(nb_tok_lp, k=k_nb)  # (beam, k_nb)
                m = beam_size * k_nb
                flat_ids: Int[Array, "m"] = top_ids.reshape((m,))
                flat_tok_sc: Float[Array, "m"] = (active.scores[:, None] + top_lp).reshape((m,))
                rep_tokens = jnp.repeat(active.tokens, k_nb, axis=0)
                rep_lens = jnp.repeat(active.lengths, k_nb, axis=0)
                rep_h1 = jnp.repeat(active.hash1, k_nb, axis=0)
                rep_h2 = jnp.repeat(active.hash2, k_nb, axis=0)
                rep_pstates = jax.tree_util.tree_map(
                    lambda x: jnp.repeat(x, k_nb, axis=0), active.pred_states
                )

                can_write = rep_lens < max_output_len
                write_pos = jnp.minimum(rep_lens, max_output_len - 1)
                row_idx = jnp.arange(m)
                new_tokens = rep_tokens.at[row_idx, write_pos].set(
                    jnp.where(can_write, flat_ids, rep_tokens[row_idx, write_pos])
                )
                tok_u = flat_ids.astype(jnp.uint32) + jnp.uint32(1)
                new_pvecs, new_pstates = vmap_pred_step(flat_ids, rep_pstates)

                expanded = _BeamBucket(
                    scores=flat_tok_sc,
                    tokens=new_tokens,
                    lengths=jnp.minimum(rep_lens + jnp.int32(1), max_output_len),
                    hash1=jnp.where(can_write, (rep_h1 * hash_p1) ^ tok_u, rep_h1),
                    hash2=jnp.where(can_write, rep_h2 * hash_p2 + tok_u, rep_h2),
                    pred_vecs=new_pvecs,
                    pred_states=new_pstates,
                )

                # 2a. d = 0 transitions (stay on frame t for next symbol step)
                if zero_idx >= 0:
                    allow_d0 = active_frame & ((sym_idx + 1) < max_symbols_per_step)
                    d0_sc = jnp.where(
                        allow_d0,
                        flat_tok_sc + jnp.repeat(dur_lp[:, zero_idx], k_nb, axis=0),
                        _NEG_INF,
                    )
                    next_active = _merge_and_prune(replace(expanded, scores=d0_sc))
                else:
                    next_active = empty_bucket

                # 2b. d > 0 transitions: merge existing future bucket, blank, and non-blank together
                fut_list = list(carry.future)
                blank_lp = tok_lp[:, blank_id]
                for k, d in pos_durations:
                    in_bounds = active_frame & ((t + d) <= enc_len)
                    b_sc = jnp.where(in_bounds, active.scores + blank_lp + dur_lp[:, k], _NEG_INF)
                    d_sc = jnp.where(
                        in_bounds,
                        flat_tok_sc + jnp.repeat(dur_lp[:, k], k_nb, axis=0),
                        _NEG_INF,
                    )
                    fut_list[d - 1] = _merge_buckets(
                        fut_list[d - 1],
                        replace(active, scores=b_sc),
                        replace(expanded, scores=d_sc),
                    )

                return _BeamSymCarry(active=next_active, future=tuple(fut_list)), None

            sym_final, _ = jax.lax.scan(
                _sym_step,
                _BeamSymCarry(active=curr_bucket, future=shifted_future),
                jnp.arange(max_symbols_per_step, dtype=jnp.int32),
            )
            # Freeze future ring buffer once t >= enc_len so future[0] holds buckets[enc_len]
            next_future: tuple[_BeamBucket, ...] = jax.tree_util.tree_map(
                lambda new_v, old_v: jnp.where(active_frame, new_v, old_v),
                sym_final.future,
                future,
            )
            return next_future, None

        final_future, _ = jax.lax.scan(_time_step, init_future, (t_indices, enc_out))
        final_bucket = final_future[0]
        f_tokens, f_lens, f_scores = final_bucket.tokens, final_bucket.lengths, final_bucket.scores

        if length_penalty != 0.0:
            norm = jnp.maximum(1, f_lens).astype(jnp.float32) ** length_penalty
            rank_scores = jnp.where(jnp.isfinite(f_scores), f_scores / norm, _NEG_INF)
            order = jnp.argsort(-rank_scores)
            f_tokens, f_lens, f_scores = f_tokens[order], f_lens[order], f_scores[order]

        return BeamOutput(tokens=f_tokens, lengths=f_lens, scores=f_scores)

    compiled = jax.jit(jax.vmap(_decode_one, in_axes=(0, 0)))

    @jaxtyped(typechecker=typechecked)
    def decode_batch(
        enc_out: Float[Array, "batch time enc_dim"],
        enc_lens: Int[Array, "batch"],
    ) -> BeamOutput:
        return cast(BeamOutput, compiled(enc_out, enc_lens))

    return decode_batch


@jaxtyped(typechecker=typechecked)
def tdt_greedy_decode(
    enc_out: Float[Array, "time enc_dim"],
    enc_len: int,
    decode_fns: TDTDecodeFns,
    durations: tuple[int, ...],
    blank_id: int = 0,
    max_symbols_per_step: int = 10,
) -> DecodeResult:
    """Greedy TDT decoding (Algorithm 2 of Xu et al., 2023) with frame skipping."""
    duration_counts = {d: 0 for d in durations}
    if enc_len <= 0:
        return DecodeResult((), 0.0, 0, 0, duration_counts)

    pos_indices = [k for k, d in enumerate(durations) if d > 0]
    pred_vec, pred_state = decode_fns.init_pred_state()
    tokens: list[int] = []
    score = 0.0
    t = 0
    symbols_at_frame = 0
    num_steps = 0

    while t < enc_len:
        tok_lp_j, dur_lp_j = decode_fns.join_log_probs(enc_out[t], pred_vec[None, :])
        tok_lp = np.asarray(tok_lp_j[0], dtype=np.float64)
        dur_lp = np.asarray(dur_lp_j[0], dtype=np.float64)

        tok_id = int(np.argmax(tok_lp))
        num_steps += 1

        if tok_id == blank_id:
            best_pos_k = max(pos_indices, key=lambda k: dur_lp[k])
            dur = durations[best_pos_k]
            score += float(tok_lp[tok_id] + dur_lp[best_pos_k])
            duration_counts[dur] += 1
            t += dur
            symbols_at_frame = 0
        else:
            best_k = int(np.argmax(dur_lp))
            dur = durations[best_k]
            score += float(tok_lp[tok_id] + dur_lp[best_k])
            duration_counts[dur] += 1
            tokens.append(tok_id)
            pred_vec, pred_state = decode_fns.pred_step(jnp.int32(tok_id), pred_state)
            if dur == 0:
                symbols_at_frame += 1
                if symbols_at_frame >= max_symbols_per_step:
                    t += 1
                    symbols_at_frame = 0
            else:
                t += dur
                symbols_at_frame = 0

    return DecodeResult(tuple(tokens), score, num_steps, enc_len, duration_counts)


@jaxtyped(typechecker=typechecked)
def tdt_beam_search(
    enc_out: Float[Array, "time enc_dim"],
    enc_len: int,
    decode_fns: TDTDecodeFns,
    durations: tuple[int, ...],
    blank_id: int = 0,
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    top_k_tokens: int | None = None,
    length_penalty: float = 0.0,
) -> list[BeamHypothesis]:
    """Time-synchronous TDT beam search over joint (token, duration) paths."""
    if enc_len <= 0:
        return [BeamHypothesis(tokens=(), score=0.0)]

    zero_idx = durations.index(0) if 0 in durations else -1
    pos_durations = tuple((k, d) for k, d in enumerate(durations) if d > 0)

    init_vec, init_state = decode_fns.init_pred_state()
    state_cache: dict[tuple[int, ...], tuple[Float[Array, "pred_dim"], PyTree]] = {
        (): (init_vec, init_state)
    }

    def get_pred_vec(prefix: tuple[int, ...]) -> Float[Array, "pred_dim"]:
        entry = state_cache.get(prefix)
        if entry is not None:
            return entry[0]
        parent = prefix[:-1]
        if parent not in state_cache:
            get_pred_vec(parent)
        _, parent_state = state_cache[parent]
        vec, next_state = decode_fns.pred_step(jnp.int32(prefix[-1]), parent_state)
        state_cache[prefix] = (vec, next_state)
        return vec

    buckets: list[dict[tuple[int, ...], float]] = [{} for _ in range(enc_len + 1)]
    buckets[0][()] = 0.0

    for t in range(enc_len):
        bucket_t = buckets[t]
        if not bucket_t:
            continue

        active = sorted(bucket_t.items(), key=lambda kv: kv[1], reverse=True)[:beam_size]
        buckets[t] = {}
        enc_frame_t = enc_out[t]

        for sym_step in range(max_symbols_per_step):
            if not active:
                break

            n_active = len(active)
            pred_vec_list = [get_pred_vec(toks) for toks, _ in active]
            if n_active < beam_size:
                pred_vec_list.extend([init_vec] * (beam_size - n_active))

            tok_lp_batch_j, dur_lp_batch_j = decode_fns.join_log_probs(
                enc_frame_t, jnp.stack(pred_vec_list, axis=0)
            )
            tok_lp_batch = np.asarray(tok_lp_batch_j[:n_active], dtype=np.float64)
            dur_lp_batch = np.asarray(dur_lp_batch_j[:n_active], dtype=np.float64)

            vocab_size = tok_lp_batch.shape[1]
            k_expand = (
                min(vocab_size, top_k_tokens)
                if top_k_tokens is not None
                else min(vocab_size, max(beam_size + 1, 8))
            )

            next_same_frame: dict[tuple[int, ...], float] = {}
            for idx, (tokens, base_score) in enumerate(active):
                tok_lp, dur_lp = tok_lp_batch[idx], dur_lp_batch[idx]

                blank_lp = float(tok_lp[blank_id])
                for k, d in pos_durations:
                    if t + d <= enc_len:
                        _merge_hyp(buckets[t + d], tokens, base_score + blank_lp + float(dur_lp[k]))

                cand_ids = (
                    np.argpartition(tok_lp, -k_expand)[-k_expand:]
                    if k_expand < vocab_size
                    else np.arange(vocab_size)
                )
                for v_np in cand_ids:
                    v = int(v_np)
                    if v == blank_id:
                        continue
                    tok_score = base_score + float(tok_lp[v])
                    new_tokens = tokens + (v,)
                    if zero_idx >= 0 and (sym_step + 1) < max_symbols_per_step:
                        _merge_hyp(next_same_frame, new_tokens, tok_score + float(dur_lp[zero_idx]))
                    for k, d in pos_durations:
                        if t + d <= enc_len:
                            _merge_hyp(buckets[t + d], new_tokens, tok_score + float(dur_lp[k]))

            if not next_same_frame:
                break
            active = sorted(next_same_frame.items(), key=lambda kv: kv[1], reverse=True)[:beam_size]

    final_bucket = buckets[enc_len]
    if not final_bucket:
        return [BeamHypothesis(tokens=(), score=-np.inf)]

    def rank_key(item: tuple[tuple[int, ...], float]) -> float:
        toks, sc = item
        return sc if length_penalty == 0.0 else sc / (max(1, len(toks)) ** length_penalty)

    ranked = sorted(final_bucket.items(), key=rank_key, reverse=True)[:beam_size]
    return [BeamHypothesis(tokens=toks, score=sc) for toks, sc in ranked]


def _bucket_time(t_max: int) -> int:
    for b in (64, 256, 512, 768, 1024, 1536, 2048, 3072, 4096):
        if t_max <= b:
            return b
    return ((t_max + 511) // 512) * 512


def decode_dataset(
    model: TDTModel,
    params: PyTree,
    feats_list: Sequence[np.ndarray],
    mode: str = "beam",
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    length_penalty: float = 0.0,
    encode_batch_size: int = 32,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> tuple[list[tuple[int, ...]], dict[str, float]]:
    """Encode and decode a dataset using length-sorted batched on-device decoders."""
    enc_mod = cast(nn.Module, model.encoder)
    enc_params = cast(Mapping[str, Any], params)["encoder"]
    t_start = time.time()

    @jax.jit
    def encode_fn(
        feats: Float[Array, "batch time feat"],
        lengths: Int[Array, "batch"],
    ) -> tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]]:
        return cast(
            tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]],
            enc_mod.apply({"params": enc_params}, feats, lengths, deterministic=True),
        )

    if mode == "greedy":
        greedy_batch_fn = make_jit_greedy_decoder(
            model, params, max_symbols_per_step=max_symbols_per_step
        )
        beam_batch_fn = None
    elif mode == "beam":
        greedy_batch_fn = None
        beam_batch_fn = make_jit_beam_decoder(
            model,
            params,
            beam_size=beam_size,
            max_symbols_per_step=max_symbols_per_step,
            length_penalty=length_penalty,
        )
    else:
        raise ValueError(f"Unknown decode mode {mode!r}; expected 'greedy' or 'beam'")

    n_utts = len(feats_list)
    predictions: list[tuple[int, ...]] = [() for _ in range(n_utts)]
    total_steps = 0
    total_enc_frames = 0
    total_dur_counts: dict[int, int] = {d: 0 for d in model.durations}
    batch_size = encode_batch_size if mode == "greedy" else min(encode_batch_size, 16)
    pad_bsz = min(batch_size, max(n_utts, 1))
    order = sorted(range(n_utts), key=lambda idx: feats_list[idx].shape[0])
    done = 0

    for start in range(0, n_utts, batch_size):
        chunk_idx = order[start : start + batch_size]
        bsz = len(chunk_idx)
        feat_dim = feats_list[chunk_idx[0]].shape[1]
        padded_t = _bucket_time(max(feats_list[idx].shape[0] for idx in chunk_idx))

        feats_np = np.zeros((pad_bsz, padded_t, feat_dim), dtype=np.float32)
        lens_np = np.zeros((pad_bsz,), dtype=np.int32)
        for i, idx in enumerate(chunk_idx):
            f = feats_list[idx]
            feats_np[i, : f.shape[0], :] = f
            lens_np[i] = f.shape[0]

        enc_out, enc_lens = encode_fn(jnp.asarray(feats_np), jnp.asarray(lens_np))
        total_enc_frames += int(np.sum(np.asarray(enc_lens)[:bsz]))

        if greedy_batch_fn is not None:
            g_out: GreedyOutput = jax.device_get(greedy_batch_fn(enc_out, enc_lens))
            total_steps += int(np.sum(g_out.num_steps[:bsz]))
            for k, d in enumerate(model.durations):
                total_dur_counts[d] += int(np.sum(g_out.dur_counts[:bsz, k]))
            for i, idx in enumerate(chunk_idx):
                predictions[idx] = tuple(int(x) for x in g_out.tokens[i, : int(g_out.lengths[i])])
        else:
            assert beam_batch_fn is not None
            b_out: BeamOutput = jax.device_get(beam_batch_fn(enc_out, enc_lens))
            for i, idx in enumerate(chunk_idx):
                predictions[idx] = tuple(
                    int(x) for x in b_out.tokens[i, 0, : int(b_out.lengths[i, 0])]
                )

        done += bsz
        if on_progress is not None:
            on_progress(done, n_utts, time.time() - t_start)

    stats: dict[str, float] = {
        "enc_frames": float(total_enc_frames),
        "decode_steps": float(total_steps),
        "frames_per_step": float(total_enc_frames / max(total_steps, 1)) if total_steps > 0 else 0.0,
    }
    total_dur = sum(total_dur_counts.values())
    for d, cnt in total_dur_counts.items():
        stats[f"dur_{d}_frac"] = float(cnt / total_dur) if total_dur > 0 else 0.0
    return predictions, stats
