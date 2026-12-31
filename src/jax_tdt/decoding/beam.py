"""On-device jax.lax.scan + vmap TDT beam search decoder."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import cast

import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Bool, Float, Int, PyTree, UInt
import numpy as np
import typeguard

from jax_tdt import model as tdt_model
from jax_tdt.decoding import step

_NEG_INF = -jnp.inf
_HASH_P1 = np.uint32(1000003)
_HASH_P2 = np.uint32(2654435761)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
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
@dataclasses.dataclass(frozen=True)
class _BeamSymCarry:
    """Inner jax.lax.scan carry over max_symbols_per_step within one frame."""

    active: _BeamBucket
    future: tuple[_BeamBucket, ...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BeamOutput:
    """Top-K beam search hypotheses sorted best-first (single or batched)."""

    tokens: Int[Array, "*batch beam max_len"]
    lengths: Int[Array, "*batch beam"]
    scores: Float[Array, "*batch beam"]


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def _safe_logsumexp(vals: Float[Array, "n m"]) -> Float[Array, "n"]:
    """Row-wise logsumexp returning -inf for all--inf rows."""
    m = jnp.max(vals, axis=-1, keepdims=True)
    all_neginf = jnp.isneginf(m)
    safe_m = jnp.where(all_neginf, jnp.float32(0.0), m)
    out = safe_m + jnp.log(
        jnp.sum(jnp.exp(vals - safe_m), axis=-1, keepdims=True)
    )
    return jnp.squeeze(jnp.where(all_neginf, _NEG_INF, out), axis=-1)


def make_jit_beam_decoder(
    model: tdt_model.TDTModel,
    params: PyTree,
    *,
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    top_k_tokens: int | None = None,
    length_penalty: float = 0.0,
    max_output_len: int = 256,
) -> Callable[
    [Float[Array, "batch time enc_dim"], Int[Array, "batch"]], BeamOutput
]:
    """Build a vmap-batched, on-device jax.lax.scan TDT beam search decoder.

    Maintains a d_max-slot future ring buffer of hypothesis buckets across
    jax.lax.scan over encoder frames and merges duplicate prefixes in O(C^2)
    via 64-bit rolling hashes and exact logaddexp.
    """
    raw = step.make_raw_step_fns(model, params)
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

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def _merge_and_prune(bucket: _BeamBucket) -> _BeamBucket:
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
        pruned: _BeamBucket = jax.tree_util.tree_map(
            lambda a: a[top_idx], bucket
        )
        return dataclasses.replace(pruned, scores=top_scores)

    def _merge_buckets(*buckets: _BeamBucket) -> _BeamBucket:
        combined: _BeamBucket = jax.tree_util.tree_map(
            lambda *xs: jnp.concatenate(xs, axis=0), *buckets
        )
        return _merge_and_prune(combined)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def _decode_one(
        enc_out: Float[Array, "time enc_dim"],
        enc_len: Int[Array, ""],
    ) -> BeamOutput:
        init_vec, init_state = raw.init_pred_state()
        b_pvecs = jnp.broadcast_to(
            init_vec[None, :], (beam_size, init_vec.shape[0])
        )
        b_pstates = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[None, ...], (beam_size, *x.shape)),
            init_state,
        )
        empty_bucket = _BeamBucket(
            scores=jnp.full((beam_size,), _NEG_INF, dtype=jnp.float32),
            tokens=jnp.full(
                (beam_size, max_output_len), blank_id, dtype=jnp.int32
            ),
            lengths=jnp.zeros((beam_size,), dtype=jnp.int32),
            hash1=jnp.zeros((beam_size,), dtype=jnp.uint32),
            hash2=jnp.zeros((beam_size,), dtype=jnp.uint32),
            pred_vecs=b_pvecs,
            pred_states=b_pstates,
        )
        init_bucket_0 = dataclasses.replace(
            empty_bucket, scores=empty_bucket.scores.at[0].set(0.0)
        )
        init_future: tuple[_BeamBucket, ...] = (init_bucket_0,) + (
            empty_bucket,
        ) * (d_max - 1)

        is_blank_vocab: Bool[Array, "vocab"] = (
            jnp.arange(vocab_size) == blank_id
        )
        t_indices: Int[Array, "time"] = jnp.arange(
            enc_out.shape[0], dtype=jnp.int32
        )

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

                nb_tok_lp = jnp.where(is_blank_vocab[None, :], _NEG_INF, tok_lp)
                top_lp, top_ids = jax.lax.top_k(nb_tok_lp, k=k_nb)
                m = beam_size * k_nb
                flat_ids: Int[Array, "m"] = top_ids.reshape((m,))
                flat_tok_sc: Float[Array, "m"] = (
                    active.scores[:, None] + top_lp
                ).reshape((m,))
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
                    jnp.where(
                        can_write, flat_ids, rep_tokens[row_idx, write_pos]
                    )
                )
                tok_u = flat_ids.astype(jnp.uint32) + jnp.uint32(1)
                new_pvecs, new_pstates = vmap_pred_step(flat_ids, rep_pstates)

                expanded = _BeamBucket(
                    scores=flat_tok_sc,
                    tokens=new_tokens,
                    lengths=jnp.minimum(
                        rep_lens + jnp.int32(1), max_output_len
                    ),
                    hash1=jnp.where(
                        can_write, (rep_h1 * hash_p1) ^ tok_u, rep_h1
                    ),
                    hash2=jnp.where(
                        can_write, rep_h2 * hash_p2 + tok_u, rep_h2
                    ),
                    pred_vecs=new_pvecs,
                    pred_states=new_pstates,
                )

                if zero_idx >= 0:
                    allow_d0 = active_frame & (
                        (sym_idx + 1) < max_symbols_per_step
                    )
                    d0_sc = jnp.where(
                        allow_d0,
                        flat_tok_sc
                        + jnp.repeat(dur_lp[:, zero_idx], k_nb, axis=0),
                        _NEG_INF,
                    )
                    next_active = _merge_and_prune(
                        dataclasses.replace(expanded, scores=d0_sc)
                    )
                else:
                    next_active = empty_bucket

                fut_list = list(carry.future)
                blank_lp = tok_lp[:, blank_id]
                for k, d in pos_durations:
                    in_bounds = active_frame & ((t + d) <= enc_len)
                    b_sc = jnp.where(
                        in_bounds,
                        active.scores + blank_lp + dur_lp[:, k],
                        _NEG_INF,
                    )
                    d_sc = jnp.where(
                        in_bounds,
                        flat_tok_sc + jnp.repeat(dur_lp[:, k], k_nb, axis=0),
                        _NEG_INF,
                    )
                    fut_list[d - 1] = _merge_buckets(
                        fut_list[d - 1],
                        dataclasses.replace(active, scores=b_sc),
                        dataclasses.replace(expanded, scores=d_sc),
                    )

                return _BeamSymCarry(
                    active=next_active, future=tuple(fut_list)
                ), None

            sym_final, _ = jax.lax.scan(
                _sym_step,
                _BeamSymCarry(active=curr_bucket, future=shifted_future),
                jnp.arange(max_symbols_per_step, dtype=jnp.int32),
            )
            next_future: tuple[_BeamBucket, ...] = jax.tree_util.tree_map(
                lambda new_v, old_v: jnp.where(active_frame, new_v, old_v),
                sym_final.future,
                future,
            )
            return next_future, None

        final_future, _ = jax.lax.scan(
            _time_step, init_future, (t_indices, enc_out)
        )
        final_bucket = final_future[0]
        f_tokens = final_bucket.tokens
        f_lens = final_bucket.lengths
        f_scores = final_bucket.scores

        if length_penalty != 0.0:
            norm = jnp.maximum(1, f_lens).astype(jnp.float32) ** length_penalty
            rank_scores = jnp.where(
                jnp.isfinite(f_scores), f_scores / norm, _NEG_INF
            )
            order = jnp.argsort(-rank_scores)
            f_tokens = f_tokens[order]
            f_lens = f_lens[order]
            f_scores = f_scores[order]

        return BeamOutput(tokens=f_tokens, lengths=f_lens, scores=f_scores)

    compiled = jax.jit(jax.vmap(_decode_one, in_axes=(0, 0)))

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def decode_batch(
        enc_out: Float[Array, "batch time enc_dim"],
        enc_lens: Int[Array, "batch"],
    ) -> BeamOutput:
        return cast(BeamOutput, compiled(enc_out, enc_lens))

    return decode_batch
