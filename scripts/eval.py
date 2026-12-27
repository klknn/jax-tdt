"""Evaluate a trained TDT checkpoint on AN4 test set with Beam Search and Greedy decoding."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import flax.serialization as serialization
import jax
import jax.numpy as jnp

from jax_tdt.data import CharTokenizer, load_an4_datasets
from jax_tdt.decoding import decode_dataset
from jax_tdt.features import (
    FeatureConfig,
    IdentityWaveformAugment,
    LogMelFeatureExtractor,
)
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.model import TDTConfig, TDTModel, build_tdt_model


def load_checkpoint(ckpt_path: Path) -> tuple[TDTModel, dict, FeatureConfig, dict]:
    meta_path = ckpt_path.with_suffix(".json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mcfg_dict = dict(meta["model_config"])
    mcfg_dict["durations"] = tuple(mcfg_dict["durations"])
    model_cfg = TDTConfig(**mcfg_dict)
    feature_cfg = FeatureConfig(**meta["feature_config"])

    model = build_tdt_model(model_cfg)
    dummy_feats = jnp.zeros((1, 32, feature_cfg.n_mels), dtype=jnp.float32)
    dummy_lens = jnp.array([32], dtype=jnp.int32)
    dummy_targets = jnp.ones((1, 4), dtype=jnp.int32)
    init_params = model.init(
        jax.random.PRNGKey(0), dummy_feats, dummy_lens, dummy_targets, deterministic=True
    )["params"]

    with open(ckpt_path, "rb") as f:
        params = serialization.from_bytes(init_params, f.read())

    return model, params, feature_cfg, meta.get("metadata", {})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TDT model on AN4")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.msgpack")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--max-symbols-per-step", type=int, default=5)
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--num-examples", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    model, params, feature_cfg, metadata = load_checkpoint(ckpt_path)
    print(f"Loaded checkpoint: {ckpt_path} (metadata={metadata})", flush=True)

    tokenizer = CharTokenizer()
    _, _, test_utts, tokenizer = load_an4_datasets(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        feature_extractor=LogMelFeatureExtractor(feature_cfg),
        waveform_augment=IdentityWaveformAugment(),
        val_speakers=0,
    )
    test_feats = [u.feats for u in test_utts]
    test_refs = [u.text for u in test_utts]

    t0 = time.time()
    greedy_ids, greedy_stats = decode_dataset(
        model,
        params,
        test_feats,
        mode="greedy",
        max_symbols_per_step=args.max_symbols_per_step,
    )
    greedy_hyps = [tokenizer.decode(ids) for ids in greedy_ids]
    g_cer = compute_cer(test_refs, greedy_hyps)
    g_wer = compute_wer(test_refs, greedy_hyps)
    print(
        f"[TDT Greedy ({time.time() - t0:.2f}s)] "
        f"CER={g_cer.error_rate * 100:.2f}% ({g_cer.edits}/{g_cer.reference_length}) | "
        f"WER={g_wer.error_rate * 100:.2f}% ({g_wer.edits}/{g_wer.reference_length}) | "
        f"frames/step={greedy_stats.get('frames_per_step', 0.0):.2f}",
        flush=True,
    )
    dur_summary = ", ".join(
        f"d={d}: {greedy_stats.get(f'dur_{d}_frac', 0.0) * 100:.1f}%"
        for d in model.durations
    )
    print(f"  Duration distribution (greedy): {dur_summary}", flush=True)

    t1 = time.time()
    beam_ids, _ = decode_dataset(
        model,
        params,
        test_feats,
        mode="beam",
        beam_size=args.beam_size,
        max_symbols_per_step=args.max_symbols_per_step,
        length_penalty=args.length_penalty,
    )
    beam_hyps = [tokenizer.decode(ids) for ids in beam_ids]
    b_cer = compute_cer(test_refs, beam_hyps)
    b_wer = compute_wer(test_refs, beam_hyps)
    print(
        f"[TDT Beam Search (beam_size={args.beam_size}, {time.time() - t1:.2f}s)] "
        f"CER={b_cer.error_rate * 100:.2f}% ({b_cer.edits}/{b_cer.reference_length}) | "
        f"WER={b_wer.error_rate * 100:.2f}% ({b_wer.edits}/{b_wer.reference_length})",
        flush=True,
    )

    print(f"\nSample predictions (first {args.num_examples} AN4 test utterances):")
    for i in range(min(args.num_examples, len(test_refs))):
        match = "OK" if test_refs[i] == beam_hyps[i] else "DIFF"
        print(f"  [{match}] REF: {test_refs[i]}")
        if match != "OK":
            print(f"         HYP: {beam_hyps[i]}")


if __name__ == "__main__":
    main()
