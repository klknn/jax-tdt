"""Self-contained StableHLO SavedModel export & inference via `jax.export`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import cast

import flax.linen as nn
import jax
import jax.export as jexp
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree
import numpy as np

from jax_tdt.data import CharTokenizer
from jax_tdt.decoding.beam import make_jit_beam_decoder
from jax_tdt.decoding.greedy import make_jit_greedy_decoder
from jax_tdt.model import TDTModel
from jax_tdt.protocols import Tokenizer
from jax_tdt.tokenizer import SentencePieceTokenizer


def _write_bytes(path: Path, data: bytes | bytearray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def export_stablehlo(
    model: TDTModel,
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
) -> Path:
    """Export dynamic-shape `(batch, time, feat)` StableHLO inference graphs.

    Writes self-contained `.stablehlo` artifacts (`greedy.stablehlo` and
    optionally `beam.stablehlo`) with weights baked in, plus `spm.model` when
    using SentencePiece so inference needs zero model code or JSON config.
    """
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    enc_mod = cast(nn.Module, model.encoder)
    enc_params = cast(dict[str, PyTree], params)["encoder"]
    greedy_fn = make_jit_greedy_decoder(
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
        beam_fn = make_jit_beam_decoder(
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
        src_spm = Path(spm_model_path)
        dst_spm = dst / "spm.model"
        if src_spm.resolve() != dst_spm.resolve():
            shutil.copy2(src_spm, dst_spm)

    return dst


@dataclass(frozen=True)
class StableHLOASR:
    """Loaded self-contained StableHLO ASR inference graph + tokenizer."""

    exported: jexp.Exported
    tokenizer: Tokenizer
    mode: str
    min_time: int = 16

    def decode_utterances(
        self,
        feats_list: Sequence[np.ndarray],
        *,
        batch_size: int = 32,
    ) -> list[str]:
        """Run batched StableHLO inference over variable-length feature arrays."""
        n = len(feats_list)
        if n == 0:
            return []
        order = sorted(range(n), key=lambda i: feats_list[i].shape[0])
        hyps = [""] * n
        feat_dim = feats_list[0].shape[1]

        @jax.jit
        def _call(x: Array, x_len: Array):
            return self.exported.call(x, x_len)

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            bsz = len(idxs)
            raw_max = max(feats_list[i].shape[0] for i in idxs)
            t_pad = max(self.min_time, ((raw_max + 31) // 32) * 32)
            x_np = np.zeros((bsz, t_pad, feat_dim), dtype=np.float32)
            len_np = np.zeros((bsz,), dtype=np.int32)
            for bi, idx in enumerate(idxs):
                t_i = feats_list[idx].shape[0]
                x_np[bi, :t_i, :] = feats_list[idx]
                len_np[bi] = t_i

            out = _call(jnp.asarray(x_np), jnp.asarray(len_np))
            toks_np = np.asarray(out[0])
            lens_np = np.asarray(out[1])
            for bi, idx in enumerate(idxs):
                if self.mode == "beam":
                    seq = toks_np[bi, 0, : int(lens_np[bi, 0])].tolist()
                else:
                    seq = toks_np[bi, : int(lens_np[bi])].tolist()
                hyps[idx] = self.tokenizer.decode(seq)
        return hyps


def load_stablehlo(
    model_dir: str | os.PathLike[str],
    *,
    mode: str = "greedy",
) -> StableHLOASR:
    """Deserialize a StableHLO SavedModel directory without model code or JSON."""
    root = Path(model_dir)
    if mode not in ("greedy", "beam"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'greedy' or 'beam'")
    blob_path = root / f"{mode}.stablehlo"
    if not blob_path.is_file():
        raise FileNotFoundError(f"StableHLO graph not found: {blob_path}")

    exported = jexp.deserialize(bytearray(blob_path.read_bytes()))
    spm_path = root / "spm.model"
    tokenizer: Tokenizer = (
        SentencePieceTokenizer(spm_path)
        if spm_path.is_file()
        else CharTokenizer()
    )
    return StableHLOASR(exported=exported, tokenizer=tokenizer, mode=mode)
