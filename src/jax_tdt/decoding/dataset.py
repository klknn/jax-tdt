"""Length-sorted, bucketed dataset decoder backed by compiled JAX decoders."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree
import numpy as np

from jax_tdt.decoding.beam import BeamOutput, make_jit_beam_decoder
from jax_tdt.decoding.greedy import GreedyOutput, make_jit_greedy_decoder
from jax_tdt.model import TDTModel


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
    """Encode and decode a dataset using length-sorted on-device decoders."""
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
            enc_mod.apply(
                {"params": enc_params}, feats, lengths, deterministic=True
            ),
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
        raise ValueError(
            f"Unknown decode mode {mode!r}; expected 'greedy' or 'beam'"
        )

    n_utts = len(feats_list)
    predictions: list[tuple[int, ...]] = [() for _ in range(n_utts)]
    total_steps = 0
    total_enc_frames = 0
    total_dur_counts: dict[int, int] = {d: 0 for d in model.durations}
    batch_size = (
        encode_batch_size if mode == "greedy" else min(encode_batch_size, 16)
    )
    pad_bsz = min(batch_size, max(n_utts, 1))
    order = sorted(range(n_utts), key=lambda idx: feats_list[idx].shape[0])
    done = 0

    for start in range(0, n_utts, batch_size):
        chunk_idx = order[start : start + batch_size]
        bsz = len(chunk_idx)
        feat_dim = feats_list[chunk_idx[0]].shape[1]
        padded_t = _bucket_time(
            max(feats_list[idx].shape[0] for idx in chunk_idx)
        )

        feats_np = np.zeros((pad_bsz, padded_t, feat_dim), dtype=np.float32)
        lens_np = np.zeros((pad_bsz,), dtype=np.int32)
        for i, idx in enumerate(chunk_idx):
            f = feats_list[idx]
            feats_np[i, : f.shape[0], :] = f
            lens_np[i] = f.shape[0]

        enc_out, enc_lens = encode_fn(
            jnp.asarray(feats_np), jnp.asarray(lens_np)
        )
        total_enc_frames += int(np.sum(np.asarray(enc_lens)[:bsz]))

        if greedy_batch_fn is not None:
            g_out: GreedyOutput = jax.device_get(
                greedy_batch_fn(enc_out, enc_lens)
            )
            total_steps += int(np.sum(g_out.num_steps[:bsz]))
            for k, d in enumerate(model.durations):
                total_dur_counts[d] += int(np.sum(g_out.dur_counts[:bsz, k]))
            for i, idx in enumerate(chunk_idx):
                predictions[idx] = tuple(
                    int(x) for x in g_out.tokens[i, : int(g_out.lengths[i])]
                )
        else:
            assert beam_batch_fn is not None
            b_out: BeamOutput = jax.device_get(beam_batch_fn(enc_out, enc_lens))
            for i, idx in enumerate(chunk_idx):
                predictions[idx] = tuple(
                    int(x)
                    for x in b_out.tokens[i, 0, : int(b_out.lengths[i, 0])]
                )

        done += bsz
        if on_progress is not None:
            on_progress(done, n_utts, time.time() - t_start)

    stats: dict[str, float] = {
        "enc_frames": float(total_enc_frames),
        "decode_steps": float(total_steps),
        "frames_per_step": (
            float(total_enc_frames / max(total_steps, 1))
            if total_steps > 0
            else 0.0
        ),
    }
    total_dur = sum(total_dur_counts.values())
    for d, cnt in total_dur_counts.items():
        stats[f"dur_{d}_frac"] = (
            float(cnt / total_dur) if total_dur > 0 else 0.0
        )
    return predictions, stats
