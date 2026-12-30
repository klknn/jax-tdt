"""Evaluate a trained TDT checkpoint on LibriSpeech splits with Greedy and Beam Search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import soundfile as sf

from jax_tdt.checkpoint import LoadedCheckpoint, load_checkpoint
from jax_tdt.decoding import decode_dataset
from jax_tdt.features import LogMelFeatureExtractor
from jax_tdt.librispeech import (
    LibriSpeechRecord,
    download_librispeech_split,
    parse_librispeech_split,
)
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.tensorboard import TensorBoardLogger


def extract_split_features(
    records: list[LibriSpeechRecord],
    extractor: LogMelFeatureExtractor,
    max_utts: int | None = None,
) -> tuple[list[np.ndarray], list[str], list[str], float]:
    """Load FLAC files and extract Log-Mel features for a LibriSpeech split."""
    subset = records[:max_utts] if max_utts is not None else records
    feats_list: list[np.ndarray] = []
    refs: list[str] = []
    utt_ids: list[str] = []
    total_audio_sec = 0.0
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        feats_list.append(extractor(wav))
        refs.append(rec.text)
        utt_ids.append(rec.utt_id)
        total_audio_sec += rec.duration_sec
    return feats_list, refs, utt_ids, total_audio_sec


def evaluate_split(
    ckpt: LoadedCheckpoint,
    split: str,
    data_dir: str | Path,
    mode: str = "both",
    beam_size: int = 8,
    max_symbols_per_step: int = 5,
    length_penalty: float = 0.0,
    max_utts: int | None = None,
    encode_batch_size: int = 32,
    num_examples: int = 10,
    output_hypotheses_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a loaded TDT checkpoint on a single LibriSpeech split."""
    split_dir = download_librispeech_split(split, data_dir)
    records = parse_librispeech_split(split_dir, max_duration_sec=None)

    extractor = LogMelFeatureExtractor(ckpt.feature_config)
    t_feat = time.time()
    feats_list, refs, utt_ids, total_audio_sec = extract_split_features(
        records, extractor, max_utts=max_utts
    )
    feat_sec = time.time() - t_feat
    print(
        f"\n=== LibriSpeech {split} | utts={len(refs)} "
        f"({total_audio_sec / 3600.0:.2f}h, {total_audio_sec:.1f}s audio, "
        f"fbank extracted in {feat_sec:.1f}s) ===",
        flush=True,
    )

    result: dict[str, Any] = {
        "split": split,
        "num_utts": len(refs),
        "audio_sec": total_audio_sec,
    }
    sample_hyps: list[str] | None = None
    sample_label = ""

    def _make_progress_cb(label: str):
        last_printed = [0]

        def _cb(done: int, total: int, elapsed: float) -> None:
            if total <= 200:
                return
            if done == total or (done - last_printed[0]) >= 256:
                last_printed[0] = done
                rate = done / max(elapsed, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(
                    f"  [{split} {label}] {done:4d}/{total} "
                    f"({elapsed:5.1f}s, {rate:4.1f} utts/s, ETA {eta:5.1f}s)",
                    flush=True,
                )

        return _cb

    if mode in ("greedy", "both"):
        t0 = time.time()
        greedy_ids, gstats = decode_dataset(
            ckpt.model,
            ckpt.params,
            feats_list,
            mode="greedy",
            max_symbols_per_step=max_symbols_per_step,
            encode_batch_size=encode_batch_size,
            on_progress=_make_progress_cb("greedy"),
        )
        g_sec = time.time() - t0
        greedy_hyps = [ckpt.tokenizer.decode(ids) for ids in greedy_ids]
        g_cer = compute_cer(refs, greedy_hyps)
        g_wer = compute_wer(refs, greedy_hyps)
        g_rtf = g_sec / max(total_audio_sec, 1e-6)
        fps = gstats.get("frames_per_step", 0.0)
        dur_dist = {
            str(d): float(gstats.get(f"dur_{d}_frac", 0.0))
            for d in ckpt.model.durations
        }

        print(
            f"[LibriSpeech {split} - TDT Greedy ({g_sec:.2f}s, RTF={g_rtf:.4f})] "
            f"CER={g_cer.error_rate * 100:.2f}% ({g_cer.edits}/{g_cer.reference_length}) | "
            f"WER={g_wer.error_rate * 100:.2f}% ({g_wer.edits}/{g_wer.reference_length}) | "
            f"frames/step={fps:.2f}",
            flush=True,
        )
        dur_str = ", ".join(
            f"d={d}: {dur_dist[str(d)] * 100:.1f}%"
            for d in ckpt.model.durations
        )
        print(f"  Duration distribution (greedy): {dur_str}", flush=True)

        result["greedy"] = {
            "cer_pct": g_cer.error_rate * 100.0,
            "cer_edits": g_cer.edits,
            "cer_ref_len": g_cer.reference_length,
            "wer_pct": g_wer.error_rate * 100.0,
            "wer_edits": g_wer.edits,
            "wer_ref_len": g_wer.reference_length,
            "frames_per_step": fps,
            "duration_distribution": dur_dist,
            "decode_sec": g_sec,
            "rtf": g_rtf,
        }
        sample_hyps = greedy_hyps
        sample_label = "Greedy"

        if output_hypotheses_dir is not None:
            _write_hypotheses(
                output_hypotheses_dir / f"{split}_greedy.jsonl",
                utt_ids,
                refs,
                greedy_hyps,
            )

    if mode in ("beam", "both"):
        t1 = time.time()
        beam_ids, _ = decode_dataset(
            ckpt.model,
            ckpt.params,
            feats_list,
            mode="beam",
            beam_size=beam_size,
            max_symbols_per_step=max_symbols_per_step,
            length_penalty=length_penalty,
            encode_batch_size=encode_batch_size,
            on_progress=_make_progress_cb(f"beam-{beam_size}"),
        )
        b_sec = time.time() - t1
        beam_hyps = [ckpt.tokenizer.decode(ids) for ids in beam_ids]
        b_cer = compute_cer(refs, beam_hyps)
        b_wer = compute_wer(refs, beam_hyps)
        b_rtf = b_sec / max(total_audio_sec, 1e-6)

        print(
            f"[LibriSpeech {split} - TDT Beam (beam_size={beam_size}, "
            f"{b_sec:.2f}s, RTF={b_rtf:.4f})] "
            f"CER={b_cer.error_rate * 100:.2f}% ({b_cer.edits}/{b_cer.reference_length}) | "
            f"WER={b_wer.error_rate * 100:.2f}% ({b_wer.edits}/{b_wer.reference_length})",
            flush=True,
        )

        result["beam"] = {
            "beam_size": beam_size,
            "length_penalty": length_penalty,
            "cer_pct": b_cer.error_rate * 100.0,
            "cer_edits": b_cer.edits,
            "cer_ref_len": b_cer.reference_length,
            "wer_pct": b_wer.error_rate * 100.0,
            "wer_edits": b_wer.edits,
            "wer_ref_len": b_wer.reference_length,
            "decode_sec": b_sec,
            "rtf": b_rtf,
        }
        sample_hyps = beam_hyps
        sample_label = f"Beam (beam_size={beam_size})"

        if output_hypotheses_dir is not None:
            _write_hypotheses(
                output_hypotheses_dir / f"{split}_beam{beam_size}.jsonl",
                utt_ids,
                refs,
                beam_hyps,
            )

    if sample_hyps is not None and num_examples > 0:
        print(
            f"\nSample predictions ({split}, {sample_label}, first {min(num_examples, len(refs))}):",
            flush=True,
        )
        for i in range(min(num_examples, len(refs))):
            match = "OK" if refs[i] == sample_hyps[i] else "DIFF"
            print(f"  [{match}] ({utt_ids[i]}) REF: {refs[i]}", flush=True)
            if match != "OK":
                print(f"         HYP: {sample_hyps[i]}", flush=True)

    return result


def _write_hypotheses(
    path: Path,
    utt_ids: list[str],
    refs: list[str],
    hyps: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for uid, ref, hyp in zip(utt_ids, refs, hyps, strict=True):
            f.write(json.dumps({"utt_id": uid, "ref": ref, "hyp": hyp}) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained TDT checkpoint on LibriSpeech splits"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints_librispeech/best.msgpack",
    )
    parser.add_argument("--data-dir", type=str, default="data/librispeech")
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["dev-clean", "test-clean"],
    )
    parser.add_argument(
        "--spm-model",
        type=str,
        default=None,
        help="Optional SentencePiece .model path overriding checkpoint metadata",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["greedy", "beam", "both"],
    )
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--max-symbols-per-step", type=int, default=5)
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument(
        "--max-utts",
        type=int,
        default=None,
        help="Limit utterances per split (default: full split)",
    )
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-hypotheses-dir", type=str, default=None)
    parser.add_argument(
        "--tb-log-dir",
        type=str,
        default=None,
        help="Optional TensorBoard log directory to record split CER/WER/RTF metrics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, spm_model_override=args.spm_model)
    print(
        f"Loaded checkpoint: {ckpt_path} | "
        f"vocab={ckpt.tokenizer.vocab_size} | "
        f"causal={ckpt.model_config.causal}, "
        f"left_context={ckpt.model_config.left_context}, "
        f"right_context={ckpt.model_config.right_context} | "
        f"metadata={ckpt.metadata}",
        flush=True,
    )

    hyp_dir = (
        Path(args.output_hypotheses_dir)
        if args.output_hypotheses_dir is not None
        else None
    )
    all_results: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_metadata": ckpt.metadata,
        "splits": {},
    }

    tb_logger = TensorBoardLogger(args.tb_log_dir)
    eval_step = int(
        ckpt.metadata.get("global_update", ckpt.metadata.get("epoch", 0))
    )

    for split in args.splits:
        res = evaluate_split(
            ckpt=ckpt,
            split=split,
            data_dir=args.data_dir,
            mode=args.mode,
            beam_size=args.beam_size,
            max_symbols_per_step=args.max_symbols_per_step,
            length_penalty=args.length_penalty,
            max_utts=args.max_utts,
            encode_batch_size=args.encode_batch_size,
            num_examples=args.num_examples,
            output_hypotheses_dir=hyp_dir,
        )
        all_results["splits"][split] = res
        tb_logger.log_split_eval(
            step=eval_step,
            split=split,
            greedy=res.get("greedy"),
            beam=res.get("beam"),
        )
    tb_logger.close()

    if args.output_json is not None:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved evaluation summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
