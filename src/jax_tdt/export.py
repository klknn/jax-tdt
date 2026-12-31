"""Self-contained StableHLO SavedModel export & inference via `jax.export`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
import os
import pathlib
import shutil
from typing import cast

import flax.linen as nn
import jax
import jax.export as jexp
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree
import numpy as np

from jax_tdt import data, protocols
from jax_tdt import model as tdt_model
from jax_tdt import tokenizer as spm_tokenizer
from jax_tdt.decoding import beam, greedy

_TIME_BUCKETS = (64, 256, 512, 1024, 1536, 2048, 3072, 4096)


def _bucket_time(t_len: int, min_time: int) -> int:
    t_req = max(t_len, min_time)
    for b in _TIME_BUCKETS:
        if t_req <= b:
            return b
    return ((t_req + 511) // 512) * 512


def _write_bytes(path: pathlib.Path, payload: bytes | bytearray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def export_stablehlo(
    model: tdt_model.TDTModel,
    params: PyTree,
    out_dir: str | os.PathLike[str],
    *,
    feat_dim: int = 80,
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    max_output_len: int = 256,
    min_time: int = 16,
    spm_model_path: str | os.PathLike[str] | None = None,
    platforms: Sequence[str] = ("cpu", "cuda"),
    save_mlir: bool = False,
) -> pathlib.Path:
    """Export dynamic-shape `(batch, time, feat)` StableHLO inference graphs.

    Writes self-contained `.stablehlo` artifacts (`greedy.stablehlo` and
    optionally `beam.stablehlo`) with weights baked in, plus `spm.model` when
    using SentencePiece so inference needs zero model code or JSON config.
    """
    dst = pathlib.Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    enc_mod = cast(nn.Module, model.encoder)
    enc_params = cast(dict[str, PyTree], params)["encoder"]
    greedy_fn = greedy.make_jit_greedy_decoder(
        model,
        params,
        max_symbols_per_step=max_symbols_per_step,
        max_output_len=max_output_len,
    )

    @jax.jit
    def _infer_greedy(
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
    ) -> tuple[Array, Array, Array, Array]:
        enc_out, enc_lens = cast(
            tuple[Array, Array],
            enc_mod.apply(
                {"params": enc_params}, feats, feat_lengths, deterministic=True
            ),
        )
        out = greedy_fn(enc_out, enc_lens)
        return out.tokens, out.lengths, out.num_steps, out.dur_counts

    b_sym, t_sym = jexp.symbolic_shape(
        "b, t", constraints=(f"t >= {min_time}", "b >= 1")
    )
    arg_specs = (
        jax.ShapeDtypeStruct((b_sym, t_sym, feat_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_sym,), jnp.int32),
    )
    plat_tuple = tuple(platforms)

    greedy_exp = jexp.export(_infer_greedy, platforms=plat_tuple)(*arg_specs)
    _write_bytes(dst / "greedy.stablehlo", greedy_exp.serialize())
    if save_mlir:
        (dst / "greedy.mlir").write_text(
            greedy_exp.mlir_module(), encoding="utf-8"
        )

    if beam_size > 0:
        beam_fn = beam.make_jit_beam_decoder(
            model,
            params,
            beam_size=beam_size,
            max_symbols_per_step=max_symbols_per_step,
            max_output_len=max_output_len,
        )

        @jax.jit
        def _infer_beam(
            feats: Float[Array, "batch time feat"],
            feat_lengths: Int[Array, "batch"],
        ) -> tuple[Array, Array, Array]:
            enc_out, enc_lens = cast(
                tuple[Array, Array],
                enc_mod.apply(
                    {"params": enc_params},
                    feats,
                    feat_lengths,
                    deterministic=True,
                ),
            )
            out = beam_fn(enc_out, enc_lens)
            return out.tokens, out.lengths, out.scores

        beam_exp = jexp.export(_infer_beam, platforms=plat_tuple)(*arg_specs)
        _write_bytes(dst / "beam.stablehlo", beam_exp.serialize())
        if save_mlir:
            (dst / "beam.mlir").write_text(
                beam_exp.mlir_module(), encoding="utf-8"
            )

    if spm_model_path is not None:
        src_spm = pathlib.Path(spm_model_path)
        dst_spm = dst / "spm.model"
        if src_spm.resolve() != dst_spm.resolve():
            shutil.copy2(src_spm, dst_spm)

    return dst


@dataclasses.dataclass(frozen=True)
class StableHLOASR:
    """Loaded self-contained StableHLO ASR inference graph + tokenizer."""

    exported: jexp.Exported
    tokenizer: protocols.Tokenizer
    mode: str
    min_time: int = 16

    @functools.cached_property
    def _jit_call(
        self,
    ) -> Callable[[Array, Array], tuple[Array, ...]]:
        return jax.jit(self.exported.call)

    @functools.cached_property
    def _jit_scan(
        self,
    ) -> Callable[[Array, Array], tuple[Array, Array]]:
        exported = self.exported

        @jax.jit
        def _run(xs: Array, ls: Array) -> tuple[Array, Array]:
            def _step(_: None, pair: tuple[Array, Array]):
                x_b, l_b = pair
                out = exported.call(x_b, l_b)
                return None, (out[0], out[1])

            _, (toks, lens) = jax.lax.scan(_step, None, (xs, ls))
            return toks, lens

        return _run

    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
    ) -> tuple[Array, ...]:
        """Run the vmap-batched StableHLO graph on a `(batch, time, feat)` batch."""
        return self._jit_call(feats, feat_lengths)

    def decode_scanned(
        self,
        feats_batches: Float[Array, "num_batches batch time feat"],
        length_batches: Int[Array, "num_batches batch"],
    ) -> tuple[Array, Array]:
        """Run `jax.lax.scan` over stacked mini-batches in one XLA dispatch."""
        return self._jit_scan(feats_batches, length_batches)

    def decode_utterances(
        self,
        feats_list: Sequence[np.ndarray],
        *,
        batch_size: int = 32,
    ) -> list[str]:
        """Decode variable-length utterances via bucketed `jax.lax.scan` + `vmap`.

        Utterances are grouped by padded length bucket into `(num_batches,
        batch_size, t_bucket, feat)` tensors and executed on-device with one
        `jax.lax.scan` dispatch per bucket (avoiding per-batch Python loops and
        host-device syncs).
        """
        n = len(feats_list)
        if n == 0:
            return []
        feat_dim = feats_list[0].shape[1]
        buckets: dict[int, list[int]] = {}
        for idx, arr in enumerate(feats_list):
            t_b = _bucket_time(arr.shape[0], self.min_time)
            buckets.setdefault(t_b, []).append(idx)

        hyps = [""] * n
        for t_bucket, idxs in buckets.items():
            count = len(idxs)
            bsz = min(batch_size, count)
            n_batches = (count + bsz - 1) // bsz
            x_np = np.zeros((n_batches * bsz, t_bucket, feat_dim), np.float32)
            l_np = np.zeros((n_batches * bsz,), np.int32)
            for pos, idx in enumerate(idxs):
                arr = feats_list[idx]
                x_np[pos, : arr.shape[0], :] = arr
                l_np[pos] = arr.shape[0]

            toks, lens = self.decode_scanned(
                jnp.asarray(x_np.reshape(n_batches, bsz, t_bucket, feat_dim)),
                jnp.asarray(l_np.reshape(n_batches, bsz)),
            )
            toks_flat = np.asarray(toks).reshape(
                n_batches * bsz, *toks.shape[2:]
            )
            lens_flat = np.asarray(lens).reshape(
                n_batches * bsz, *lens.shape[2:]
            )
            for pos, idx in enumerate(idxs):
                if self.mode == "beam":
                    seq = toks_flat[pos, 0, : int(lens_flat[pos, 0])].tolist()
                else:
                    seq = toks_flat[pos, : int(lens_flat[pos])].tolist()
                hyps[idx] = self.tokenizer.decode(seq)
        return hyps


def load_stablehlo(
    model_dir: str | os.PathLike[str],
    *,
    mode: str = "greedy",
) -> StableHLOASR:
    """Deserialize a StableHLO SavedModel directory without model code or JSON."""
    root = pathlib.Path(model_dir)
    if mode not in ("greedy", "beam"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'greedy' or 'beam'")
    blob_path = root / f"{mode}.stablehlo"
    if not blob_path.is_file():
        raise FileNotFoundError(f"StableHLO graph not found: {blob_path}")

    exported = jexp.deserialize(bytearray(blob_path.read_bytes()))
    spm_path = root / "spm.model"
    tok: protocols.Tokenizer = (
        spm_tokenizer.SentencePieceTokenizer(spm_path)
        if spm_path.is_file()
        else data.CharTokenizer()
    )
    return StableHLOASR(exported=exported, tokenizer=tok, mode=mode)
