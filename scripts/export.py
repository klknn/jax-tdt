"""Export a trained `.msgpack` TDT checkpoint + Python config to StableHLO."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

from jax_tdt.checkpoint import load_params
from jax_tdt.config import TDTExperiment, load_config
from jax_tdt.data import CharTokenizer
from jax_tdt.export import export_stablehlo
from jax_tdt.protocols import Tokenizer
from jax_tdt.tokenizer import SentencePieceTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export TDT model to StableHLO."
    )
    parser.add_argument("config", type=str, help="Path to TDT config .py file.")
    parser.add_argument(
        "--ckpt", type=str, required=True, help="Path to .msgpack weights."
    )
    parser.add_argument(
        "--out", type=str, required=True, help="Output SavedModel dir."
    )
    parser.add_argument(
        "--spm-model", type=str, default=None, help="Optional spm .model path."
    )
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--max-output-len", type=int, default=256)
    parser.add_argument(
        "--mlir",
        action="store_true",
        default=False,
        help="Also save .mlir text.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not isinstance(cfg, TDTExperiment):
        raise TypeError("StableHLO export requires a TDTExperiment config.")

    spm_path = Path(args.spm_model) if args.spm_model else None
    if spm_path is None and cfg.dataset != "an4":
        candidate = (
            Path(args.ckpt).parent
            / f"spm_{cfg.spm_type}_{cfg.spm_vocab_size}.model"
        )
        if candidate.is_file():
            spm_path = candidate

    tokenizer: Tokenizer = (
        SentencePieceTokenizer(spm_path)
        if spm_path is not None
        else CharTokenizer()
    )
    model = cfg.build_model(tokenizer.vocab_size)
    template = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 32, cfg.feature_config.n_mels), jnp.float32),
        jnp.array([32], jnp.int32),
        jnp.ones((1, 4), jnp.int32),
        deterministic=True,
    )["params"]
    params = load_params(args.ckpt, template)

    out_dir = export_stablehlo(
        model,
        params,
        args.out,
        feat_dim=cfg.feature_config.n_mels,
        beam_size=args.beam_size,
        max_output_len=args.max_output_len,
        spm_model_path=spm_path,
        save_mlir=args.mlir,
    )
    print(f"Exported StableHLO SavedModel -> {out_dir}")


if __name__ == "__main__":
    main()
