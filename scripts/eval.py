"""Evaluate a StableHLO SavedModel (or Python config + `.msgpack`) on ASR splits."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf

from jax_tdt.checkpoint import load_params
from jax_tdt.config import TDTExperiment, load_config
from jax_tdt.data import CharTokenizer, load_an4_datasets
from jax_tdt.decoding import decode_dataset
from jax_tdt.export import load_stablehlo
from jax_tdt.features import (
    FeatureConfig,
    IdentityWaveformAugment,
    LogMelFeatureExtractor,
)
from jax_tdt.librispeech import (
    download_librispeech_split,
    parse_librispeech_split,
)
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.protocols import Tokenizer
from jax_tdt.tokenizer import SentencePieceTokenizer


def _load_split_feats(
    dataset: str,
    split: str,
    data_dir: str,
    extractor: LogMelFeatureExtractor,
    max_utts: int | None,
) -> tuple[list[np.ndarray], list[str], float]:
    if dataset == "an4":
        _, _, test_u, _ = load_an4_datasets(
            data_dir=data_dir,
            tokenizer=CharTokenizer(),
            feature_extractor=extractor,
            waveform_augment=IdentityWaveformAugment(),
            val_speakers=0,
        )
        subset = test_u[:max_utts] if max_utts is not None else test_u
        return (
            [u.feats for u in subset],
            [u.text for u in subset],
            sum(u.feats.shape[0] * 0.01 for u in subset),
        )
    split_dir = download_librispeech_split(split, data_dir)
    records = parse_librispeech_split(split_dir, max_duration_sec=None)
    subset = records[:max_utts] if max_utts is not None else records
    feats, refs, total_sec = [], [], 0.0
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        feats.append(extractor(wav.mean(axis=-1) if wav.ndim > 1 else wav))
        refs.append(rec.text)
        total_sec += rec.duration_sec
    return feats, refs, total_sec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate StableHLO or Flax TDT ASR."
    )
    parser.add_argument(
        "--saved-model",
        type=str,
        default=None,
        help="StableHLO SavedModel dir.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config .py path (if not using --saved-model).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help=".msgpack weights (with --config).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="librispeech",
        choices=["librispeech", "an4"],
    )
    parser.add_argument("--data-dir", type=str, default="data/librispeech")
    parser.add_argument(
        "--splits", type=str, nargs="+", default=["dev-clean", "test-clean"]
    )
    parser.add_argument(
        "--mode", type=str, default="greedy", choices=["greedy", "beam", "both"]
    )
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-utts", type=int, default=None)
    args = parser.parse_args()

    if args.saved_model is None and (args.config is None or args.ckpt is None):
        parser.error(
            "Pass either --saved-model DIR or both --config FILE --ckpt WEIGHTS."
        )

    modes = ["greedy", "beam"] if args.mode == "both" else [args.mode]

    if args.saved_model is not None:
        extractor = LogMelFeatureExtractor(FeatureConfig())
        for split in args.splits:
            feats, refs, audio_sec = _load_split_feats(
                args.dataset, split, args.data_dir, extractor, args.max_utts
            )
            for m in modes:
                asr = load_stablehlo(args.saved_model, mode=m)
                t0 = time.time()
                hyps = asr.decode_utterances(feats, batch_size=args.batch_size)
                dt = time.time() - t0
                cer = compute_cer(refs, hyps).error_rate * 100.0
                wer = compute_wer(refs, hyps).error_rate * 100.0
                print(
                    f"[StableHLO {split} {m} | {dt:.2f}s RTF={dt / max(audio_sec, 1e-6):.4f}] "
                    f"CER={cer:.2f}% WER={wer:.2f}%",
                    flush=True,
                )
        return

    cfg = load_config(args.config)
    if not isinstance(cfg, TDTExperiment):
        raise TypeError("Evaluation requires a TDTExperiment config.")
    extractor = LogMelFeatureExtractor(cfg.feature_config)
    spm_path = (
        Path(args.ckpt).parent
        / f"spm_{cfg.spm_type}_{cfg.spm_vocab_size}.model"
    )
    tokenizer: Tokenizer = (
        SentencePieceTokenizer(spm_path)
        if (cfg.dataset != "an4" and spm_path.is_file())
        else CharTokenizer()
    )
    model = cfg.build_model(tokenizer.vocab_size)
    template = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 32, extractor.feature_dim), jnp.float32),
        jnp.array([32], jnp.int32),
        jnp.ones((1, 4), jnp.int32),
        deterministic=True,
    )["params"]
    params = load_params(args.ckpt, template)

    for split in args.splits:
        feats, refs, audio_sec = _load_split_feats(
            cfg.dataset, split, args.data_dir, extractor, args.max_utts
        )
        for m in modes:
            t0 = time.time()
            pred_ids, _ = decode_dataset(
                model,
                params,
                feats,
                mode=m,
                beam_size=args.beam_size,
                encode_batch_size=args.batch_size,
            )
            dt = time.time() - t0
            hyps = [tokenizer.decode(ids) for ids in pred_ids]
            cer = compute_cer(refs, hyps).error_rate * 100.0
            wer = compute_wer(refs, hyps).error_rate * 100.0
            print(
                f"[Flax {split} {m} | {dt:.2f}s RTF={dt / max(audio_sec, 1e-6):.4f}] "
                f"CER={cer:.2f}% WER={wer:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
