"""Protocol-agnostic Python reference TDT greedy and beam search decoders."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, PyTree
import numpy as np
import typeguard

from jax_tdt.decoding import step


@dataclasses.dataclass(frozen=True)
class BeamHypothesis:
    """Single hypothesis produced by Python TDT beam search."""

    tokens: tuple[int, ...]
    score: float


@dataclasses.dataclass(frozen=True)
class DecodeResult:
    """Decoding result with TDT frame-skipping diagnostics."""

    tokens: tuple[int, ...]
    score: float
    num_steps: int
    enc_frames: int
    duration_counts: dict[int, int]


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


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def tdt_greedy_decode(
    enc_out: Float[Array, "time enc_dim"],
    enc_len: int,
    decode_fns: step.TDTDecodeFns,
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
        tok_lp_j, dur_lp_j = decode_fns.join_log_probs(
            enc_out[t], pred_vec[None, :]
        )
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
            pred_vec, pred_state = decode_fns.pred_step(
                jnp.int32(tok_id), pred_state
            )
            if dur == 0:
                symbols_at_frame += 1
                if symbols_at_frame >= max_symbols_per_step:
                    t += 1
                    symbols_at_frame = 0
            else:
                t += dur
                symbols_at_frame = 0

    return DecodeResult(
        tuple(tokens), score, num_steps, enc_len, duration_counts
    )


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def tdt_beam_search(
    enc_out: Float[Array, "time enc_dim"],
    enc_len: int,
    decode_fns: step.TDTDecodeFns,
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
    state_cache: dict[
        tuple[int, ...], tuple[Float[Array, "pred_dim"], PyTree]
    ] = {(): (init_vec, init_state)}

    def get_pred_vec(prefix: tuple[int, ...]) -> Float[Array, "pred_dim"]:
        entry = state_cache.get(prefix)
        if entry is not None:
            return entry[0]
        parent = prefix[:-1]
        if parent not in state_cache:
            get_pred_vec(parent)
        _, parent_state = state_cache[parent]
        vec, next_state = decode_fns.pred_step(
            jnp.int32(prefix[-1]), parent_state
        )
        state_cache[prefix] = (vec, next_state)
        return vec

    buckets: list[dict[tuple[int, ...], float]] = [
        {} for _ in range(enc_len + 1)
    ]
    buckets[0][()] = 0.0

    for t in range(enc_len):
        bucket_t = buckets[t]
        if not bucket_t:
            continue

        active = sorted(bucket_t.items(), key=lambda kv: kv[1], reverse=True)[
            :beam_size
        ]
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
            tok_lp_batch = np.asarray(
                tok_lp_batch_j[:n_active], dtype=np.float64
            )
            dur_lp_batch = np.asarray(
                dur_lp_batch_j[:n_active], dtype=np.float64
            )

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
                        _merge_hyp(
                            buckets[t + d],
                            tokens,
                            base_score + blank_lp + float(dur_lp[k]),
                        )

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
                        _merge_hyp(
                            next_same_frame,
                            new_tokens,
                            tok_score + float(dur_lp[zero_idx]),
                        )
                    for k, d in pos_durations:
                        if t + d <= enc_len:
                            _merge_hyp(
                                buckets[t + d],
                                new_tokens,
                                tok_score + float(dur_lp[k]),
                            )

            if not next_same_frame:
                break
            active = sorted(
                next_same_frame.items(), key=lambda kv: kv[1], reverse=True
            )[:beam_size]

    final_bucket = buckets[enc_len]
    if not final_bucket:
        return [BeamHypothesis(tokens=(), score=-np.inf)]

    def rank_key(item: tuple[tuple[int, ...], float]) -> float:
        toks, sc = item
        if length_penalty == 0.0:
            return sc
        return sc / (max(1, len(toks)) ** length_penalty)

    ranked = sorted(final_bucket.items(), key=rank_key, reverse=True)[
        :beam_size
    ]
    return [BeamHypothesis(tokens=toks, score=sc) for toks, sc in ranked]
