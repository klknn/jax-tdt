"""Greedy and Beam Search decoders for Token-and-Duration Transducer (TDT).

Decoders interact strictly with the protocol-level prediction state interface
(``init_pred_state``, ``pred_step``, ``join_step``), so they work unchanged
with any encoder, stateless or stateful prediction network, and joiner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from jax_tdt.loss import hat_token_log_probs
from jax_tdt.model import TDTModel
from jax_tdt.types import Array, Float, Int, PyTree, typechecked


@dataclass(frozen=True)
class BeamHypothesis:
    """Single hypothesis produced by TDT beam search."""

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
    if prev is None:
        bucket[tokens] = score
    else:
        bucket[tokens] = _logaddexp_scalar(prev, score)


def make_decode_fns(
    model: TDTModel,
    params: PyTree,
) -> TDTDecodeFns:
    """Build JIT-compiled decoder callbacks calling predictor & joiner directly."""
    params_map = cast(Mapping[str, Any], params)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    pred_params = params_map["predictor"]
    join_params = params_map["joiner"]

    @jax.jit
    def _init_pred_state() -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, state_b = cast(
            tuple[Array, PyTree],
            pred_mod.apply({"params": pred_params}, 1, method="init_state"),
        )
        return pred_vec_b[0], state_b

    @jax.jit
    @typechecked
    def _pred_step(
        token: Int[Array, ""],
        state: PyTree,
    ) -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, next_state_b = cast(
            tuple[Array, PyTree],
            pred_mod.apply(
                {"params": pred_params},
                token[None],
                state,
                deterministic=True,
                method="step",
            ),
        )
        return pred_vec_b[0], next_state_b

    @jax.jit
    @typechecked
    def _join_log_probs(
        enc_frame: Float[Array, "enc_dim"],
        pred_vecs: Float[Array, "batch pred_dim"],
    ) -> tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]]:
        batch = pred_vecs.shape[0]
        enc_tiled = jnp.broadcast_to(enc_frame[None, :], (batch, enc_frame.shape[0]))
        tok_logits, dur_logits = cast(
            tuple[Array, Array],
            join_mod.apply(
                {"params": join_params},
                enc_tiled,
                pred_vecs,
                method="join_step",
            ),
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


@typechecked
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
        return DecodeResult(
            tokens=(),
            score=0.0,
            num_steps=0,
            enc_frames=0,
            duration_counts=duration_counts,
        )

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
            # Blank emission must advance time by d > 0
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
        tokens=tuple(tokens),
        score=score,
        num_steps=num_steps,
        enc_frames=enc_len,
        duration_counts=duration_counts,
    )


@typechecked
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
    """Time-synchronous TDT beam search over joint (token, duration) paths.

    Maintains a bucket of active hypotheses at each frame t in [0, enc_len].
    Identical token prefixes arriving at the same frame via different alignment
    or duration paths are merged via logaddexp, and predictor states are
    evaluated lazily and cached per prefix.
    """
    if enc_len <= 0:
        return [BeamHypothesis(tokens=(), score=0.0)]

    zero_idx = durations.index(0) if 0 in durations else -1
    pos_durations = tuple((k, d) for k, d in enumerate(durations) if d > 0)

    init_vec, init_state = decode_fns.init_pred_state()
    state_cache: dict[tuple[int, ...], tuple[Array, PyTree]] = {(): (init_vec, init_state)}

    def get_pred_vec(prefix: tuple[int, ...]) -> Array:
        entry = state_cache.get(prefix)
        if entry is not None:
            return entry[0]
        # Recursively ensure parent prefix state exists (always cached in practice)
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

            pred_vecs_batch = jnp.stack(pred_vec_list, axis=0)
            tok_lp_batch_j, dur_lp_batch_j = decode_fns.join_log_probs(
                enc_frame_t, pred_vecs_batch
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
                tok_lp = tok_lp_batch[idx]
                dur_lp = dur_lp_batch[idx]

                # 1. Blank transitions (strictly d > 0 and t + d <= enc_len)
                blank_lp = float(tok_lp[blank_id])
                for k, d in pos_durations:
                    t_next = t + d
                    if t_next <= enc_len:
                        new_score = base_score + blank_lp + float(dur_lp[k])
                        _merge_hyp(buckets[t_next], tokens, new_score)

                # 2. Top-K non-blank token transitions
                if k_expand < vocab_size:
                    cand_ids = np.argpartition(tok_lp, -k_expand)[-k_expand:]
                else:
                    cand_ids = np.arange(vocab_size)

                for v_np in cand_ids:
                    v = int(v_np)
                    if v == blank_id:
                        continue
                    tok_score = base_score + float(tok_lp[v])
                    new_tokens = tokens + (v,)

                    # d = 0 (stay on same frame t)
                    if zero_idx >= 0 and (sym_step + 1) < max_symbols_per_step:
                        _merge_hyp(
                            next_same_frame,
                            new_tokens,
                            tok_score + float(dur_lp[zero_idx]),
                        )

                    # d > 0 (jump to t + d <= enc_len)
                    for k, d in pos_durations:
                        t_next = t + d
                        if t_next <= enc_len:
                            _merge_hyp(
                                buckets[t_next],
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

    ranked = sorted(final_bucket.items(), key=rank_key, reverse=True)[:beam_size]
    return [BeamHypothesis(tokens=toks, score=sc) for toks, sc in ranked]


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
    """Encode and decode a dataset with either TDT 'beam' or 'greedy' decoding."""
    decode_fns = make_decode_fns(model, params)
    enc_mod = cast(nn.Module, model.encoder)
    enc_params = cast(Mapping[str, Any], params)["encoder"]
    t_start = time.time()

    @jax.jit
    def encode_fn(
        feats: Float[Array, "batch time feat"],
        lengths: Int[Array, "batch"],
    ) -> tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]]:
        return cast(
            tuple[Array, Array],
            enc_mod.apply({"params": enc_params}, feats, lengths, deterministic=True),
        )

    predictions: list[tuple[int, ...]] = []
    total_steps = 0
    total_enc_frames = 0
    total_dur_counts: dict[int, int] = {d: 0 for d in model.durations}

    for start in range(0, len(feats_list), encode_batch_size):
        chunk = feats_list[start : start + encode_batch_size]
        bsz = len(chunk)
        feat_dim = chunk[0].shape[1]
        t_max = max(f.shape[0] for f in chunk)
        padded_t = ((t_max + 63) // 64) * 64

        feats_np = np.zeros((bsz, padded_t, feat_dim), dtype=np.float32)
        lens_np = np.zeros((bsz,), dtype=np.int32)
        for i, f in enumerate(chunk):
            feats_np[i, : f.shape[0], :] = f
            lens_np[i] = f.shape[0]

        enc_out, enc_lens = encode_fn(jnp.asarray(feats_np), jnp.asarray(lens_np))
        enc_lens_np = np.asarray(enc_lens)

        for i in range(bsz):
            e_len = int(enc_lens_np[i])
            total_enc_frames += e_len
            if mode == "greedy":
                res = tdt_greedy_decode(
                    enc_out[i],
                    e_len,
                    decode_fns,
                    durations=model.durations,
                    blank_id=model.blank_id,
                    max_symbols_per_step=max_symbols_per_step,
                )
                predictions.append(res.tokens)
                total_steps += res.num_steps
                for d, c in res.duration_counts.items():
                    total_dur_counts[d] += c
            elif mode == "beam":
                hyps = tdt_beam_search(
                    enc_out[i],
                    e_len,
                    decode_fns,
                    durations=model.durations,
                    blank_id=model.blank_id,
                    beam_size=beam_size,
                    max_symbols_per_step=max_symbols_per_step,
                    length_penalty=length_penalty,
                )
                predictions.append(hyps[0].tokens)
            else:
                raise ValueError(
                    f"Unknown decode mode: {mode!r} (expected 'beam' or 'greedy')"
                )

        if on_progress is not None:
            on_progress(len(predictions), len(feats_list), time.time() - t_start)

    stats: dict[str, float] = {"total_enc_frames": float(total_enc_frames)}
    if mode == "greedy" and total_steps > 0:
        stats["total_steps"] = float(total_steps)
        stats["frames_per_step"] = total_enc_frames / total_steps
        for d, c in total_dur_counts.items():
            stats[f"dur_{d}_frac"] = c / total_steps
    return predictions, stats
