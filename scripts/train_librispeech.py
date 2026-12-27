"""Train a Transformer + Stateless Predictor TDT model on LibriSpeech with SentencePiece."""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any, cast

import flax.serialization as serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import soundfile as sf

from jax_tdt.decoding import decode_dataset
from jax_tdt.features import FeatureConfig, LogMelFeatureExtractor, SpecAugment
from jax_tdt.librispeech import (
    GrainLibriSpeechDataLoader,
    LibriSpeechRecord,
    download_librispeech_split,
    parse_librispeech_split,
)
from jax_tdt.loss import tdt_loss
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.model import TDTConfig, TDTModel, build_tdt_model
from jax_tdt.protocols import FeatureAugmentProtocol
from jax_tdt.tokenizer import SentencePieceTokenizer
from jax_tdt.types import Array, Float, Int, PRNGKeyArray, PyTree, typechecked


def count_parameters(params: PyTree) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def save_checkpoint(
    path: Path,
    params: PyTree,
    model_config: TDTConfig,
    feature_config: FeatureConfig,
    spm_model_path: Path,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(serialization.to_bytes(params))
    meta_path = path.with_suffix(".json")
    payload = {
        "model_config": dataclasses.asdict(model_config),
        "feature_config": dataclasses.asdict(feature_config),
        "spm_model": str(spm_model_path),
        "metadata": metadata,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_grad_and_update_fns(
    model: TDTModel,
    optimizer: optax.GradientTransformation,
    feature_augment: FeatureAugmentProtocol,
    sigma: float,
    fastemit_lambda: float,
    ema_decay: float,
):
    @jax.jit
    @typechecked
    def compute_loss_and_grads(
        params: PyTree,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        targets: Int[Array, "batch target"],
        target_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> tuple[Float[Array, ""], PyTree]:
        aug_rng, drop_rng = jax.random.split(rng)
        aug_feats = feature_augment(feats, feat_lengths, aug_rng)

        def loss_fn(p: PyTree) -> Float[Array, ""]:
            tok_logits, dur_logits, enc_lengths = cast(
                tuple[Array, Array, Array],
                model.apply(
                    {"params": p},
                    aug_feats,
                    feat_lengths,
                    targets,
                    deterministic=False,
                    rngs={"dropout": drop_rng},
                ),
            )
            per_ex = tdt_loss(
                tok_logits,
                dur_logits,
                targets,
                enc_lengths,
                target_lengths,
                durations=model.durations,
                blank_id=model.blank_id,
                sigma=sigma,
                fastemit_lambda=fastemit_lambda,
            )
            return jnp.mean(per_ex)

        return jax.value_and_grad(loss_fn)(params)

    @jax.jit
    def apply_grads(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        grads: PyTree,
        step: Int[Array, ""],
    ) -> tuple[PyTree, PyTree, optax.OptState, Float[Array, ""]]:
        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        eff_decay = jnp.minimum(
            ema_decay,
            (1.0 + step.astype(jnp.float32)) / (10.0 + step.astype(jnp.float32)),
        )
        new_ema_params = jax.tree_util.tree_map(
            lambda e, p: eff_decay * e + (1.0 - eff_decay) * p,
            ema_params,
            new_params,
        )
        return new_params, new_ema_params, new_opt_state, grad_norm

    return compute_loss_and_grads, apply_grads


def _extract_eval_feats(
    records: list[LibriSpeechRecord],
    extractor: LogMelFeatureExtractor,
    max_utts: int | None = None,
) -> tuple[list[np.ndarray], list[str]]:
    subset = records[:max_utts] if max_utts is not None else records
    feats_list: list[np.ndarray] = []
    refs: list[str] = []
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        feats_list.append(extractor(wav))
        refs.append(rec.text)
    return feats_list, refs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Transformer + Stateless Predictor TDT on LibriSpeech with SentencePiece"
    )
    parser.add_argument("--data-dir", type=str, default="data/librispeech")
    parser.add_argument("--save-dir", type=str, default="checkpoints_librispeech")
    parser.add_argument("--train-splits", type=str, nargs="+", default=["train-clean-100"])
    parser.add_argument("--dev-split", type=str, default="dev-clean")
    parser.add_argument("--test-split", type=str, default="test-clean")
    parser.add_argument("--spm-vocab-size", type=int, default=512)
    parser.add_argument("--spm-type", type=str, default="bpe", choices=["bpe", "unigram"])
    parser.add_argument("--max-duration-sec", type=float, default=16.7)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--worker-count", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--fastemit-lambda", type=float, default=0.0)
    parser.add_argument("--durations", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use causal Conv2D subsampling and causal self-attention for streaming",
    )
    parser.add_argument(
        "--left-context",
        type=int,
        default=64,
        help="Local attention left context in subsampled frames (64 = 2.56s at 40ms/frame)",
    )
    parser.add_argument("--right-context", type=int, default=None)
    parser.add_argument("--pred-embed-dim", type=int, default=128)
    parser.add_argument("--pred-context-size", type=int, default=2)
    parser.add_argument("--joint-dim", type=int, default=320)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-max-utts", type=int, default=200)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"JAX devices: {jax.devices()}", flush=True)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_records: list[LibriSpeechRecord] = []
    for sp in args.train_splits:
        sp_dir = download_librispeech_split(sp, args.data_dir)
        train_records.extend(
            parse_librispeech_split(sp_dir, max_duration_sec=args.max_duration_sec)
        )
    dev_dir = download_librispeech_split(args.dev_split, args.data_dir)
    dev_records = parse_librispeech_split(dev_dir, max_duration_sec=None)
    test_dir = download_librispeech_split(args.test_split, args.data_dir)
    test_records = parse_librispeech_split(test_dir, max_duration_sec=None)

    train_hours = sum(r.duration_sec for r in train_records) / 3600.0
    print(
        f"LibriSpeech loaded | train={len(train_records)} ({train_hours:.1f}h), "
        f"dev={len(dev_records)}, test={len(test_records)}",
        flush=True,
    )

    spm_prefix = save_dir / f"spm_{args.spm_type}_{args.spm_vocab_size}"
    spm_model_path = spm_prefix.with_suffix(".model")
    if spm_model_path.exists():
        tokenizer = SentencePieceTokenizer(spm_model_path)
    else:
        tokenizer = SentencePieceTokenizer.train(
            (r.text for r in train_records),
            model_prefix=spm_prefix,
            vocab_size=args.spm_vocab_size,
            model_type=args.spm_type,
        )
    print(
        f"SentencePiece tokenizer ready: {spm_model_path} "
        f"(vocab_size={tokenizer.vocab_size} incl. blank=0)",
        flush=True,
    )

    feature_cfg = FeatureConfig()
    extractor = LogMelFeatureExtractor(feature_cfg)
    feature_augment = SpecAugment(
        freq_mask_param=20,
        num_freq_masks=2,
        time_mask_param=45,
        num_time_masks=2,
        max_time_mask_ratio=0.1,
    )

    train_loader = GrainLibriSpeechDataLoader(
        train_records,
        tokenizer=tokenizer,
        feature_extractor=extractor,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        speed_factors=(0.9, 1.0, 1.1),
        seed=args.seed,
        time_buckets=(640, 1152, 1536, 1920),
        target_buckets=(48, 96, 128),
        worker_count=args.worker_count,
    )

    model_cfg = TDTConfig(
        vocab_size=tokenizer.vocab_size,
        blank_id=tokenizer.blank_id,
        durations=tuple(args.durations),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        conv_channels=args.conv_channels,
        encoder_dropout=args.dropout,
        causal=args.causal,
        left_context=args.left_context,
        right_context=args.right_context,
        pred_embed_dim=args.pred_embed_dim,
        pred_context_size=args.pred_context_size,
        joint_dim=args.joint_dim,
        joint_dropout=args.dropout,
    )
    model = build_tdt_model(model_cfg)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params = model.init(
        init_rng,
        jnp.zeros((2, 64, extractor.feature_dim), dtype=jnp.float32),
        jnp.array([64, 48], dtype=jnp.int32),
        jnp.ones((2, 8), dtype=jnp.int32),
        deterministic=True,
    )["params"]
    ema_params = jax.tree_util.tree_map(jnp.copy, params)

    n_params = count_parameters(params)
    pred_params = count_parameters(params["predictor"])
    print(
        f"Model parameters: total={n_params:,} ({n_params / 1e6:.2f}M), "
        f"stateless predictor={pred_params:,} | "
        f"streaming causal={model_cfg.causal}, left_context={model_cfg.left_context}, "
        f"right_context={model_cfg.right_context}",
        flush=True,
    )

    updates_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_updates = args.epochs * updates_per_epoch
    warmup_updates = max(1, int(total_updates * args.warmup_ratio))

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=args.lr,
        warmup_steps=warmup_updates,
        decay_steps=total_updates,
        end_value=1e-5,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(
            learning_rate=schedule,
            b1=0.9,
            b2=0.98,
            eps=1e-8,
            weight_decay=args.weight_decay,
        ),
    )
    opt_state = optimizer.init(params)

    compute_loss_and_grads, apply_grads = build_grad_and_update_fns(
        model=model,
        optimizer=optimizer,
        feature_augment=feature_augment,
        sigma=args.sigma,
        fastemit_lambda=args.fastemit_lambda,
        ema_decay=args.ema_decay,
    )

    dev_feats, dev_refs = _extract_eval_feats(
        dev_records, extractor, max_utts=args.eval_max_utts
    )

    best_dev_wer = float("inf")
    global_update = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        losses: list[float] = []
        gnorms: list[float] = []
        accum_grads: PyTree | None = None
        accum_count = 0

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            loss, grads = compute_loss_and_grads(
                params,
                jnp.asarray(batch.feats),
                jnp.asarray(batch.feat_lengths),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.target_lengths),
                step_rng,
            )
            losses.append(float(loss))
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = jax.tree_util.tree_map(jnp.add, accum_grads, grads)
            accum_count += 1

            if accum_count == args.grad_accum:
                mean_grads = jax.tree_util.tree_map(
                    lambda g: g / float(args.grad_accum), accum_grads
                )
                params, ema_params, opt_state, gnorm = apply_grads(
                    params, ema_params, opt_state, mean_grads, jnp.int32(global_update)
                )
                gnorms.append(float(gnorm))
                accum_grads = None
                accum_count = 0
                global_update += 1

                if global_update % 200 == 0:
                    recent_loss = float(np.mean(losses[-200 * args.grad_accum :]))
                    cur_lr_mid = float(np.asarray(schedule(global_update)))
                    elapsed = time.time() - ep_t0
                    print(
                        f"  [Epoch {epoch:3d} | upd {global_update:5d}/{total_updates} | {elapsed:5.1f}s] "
                        f"lr={cur_lr_mid:.2e} | loss={recent_loss:6.2f} | gnorm={float(gnorm):5.2f}",
                        flush=True,
                    )

        ep_sec = time.time() - ep_t0
        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_gnorm = float(np.mean(gnorms)) if gnorms else 0.0
        cur_lr = float(np.asarray(schedule(global_update)))

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if should_eval:
            pred_ids, gstats = decode_dataset(
                model, ema_params, dev_feats, mode="greedy", max_symbols_per_step=5
            )
            dev_hyps = [tokenizer.decode(ids) for ids in pred_ids]
            dev_cer = compute_cer(dev_refs, dev_hyps).error_rate * 100.0
            dev_wer = compute_wer(dev_refs, dev_hyps).error_rate * 100.0
            fps = gstats.get("frames_per_step", 0.0)

            improved = ""
            if dev_wer < best_dev_wer:
                best_dev_wer = dev_wer
                save_checkpoint(
                    save_dir / "best.msgpack",
                    ema_params,
                    model_cfg,
                    feature_cfg,
                    spm_model_path,
                    {
                        "epoch": epoch,
                        "global_update": global_update,
                        "dev_greedy_cer": dev_cer,
                        "dev_greedy_wer": dev_wer,
                    },
                )
                improved = " *BEST*"

            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:5.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_loss:6.2f} | "
                f"gnorm={mean_gnorm:5.2f} | dev_CER={dev_cer:5.2f}% | "
                f"dev_WER={dev_wer:5.2f}% | frames/step={fps:.2f}{improved}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:5.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_loss:6.2f} | gnorm={mean_gnorm:5.2f}",
                flush=True,
            )

    # Final evaluation on test split
    best_path = save_dir / "best.msgpack"
    with open(best_path, "rb") as f:
        best_params = serialization.from_bytes(params, f.read())

    test_feats, test_refs = _extract_eval_feats(
        test_records, extractor, max_utts=args.eval_max_utts
    )
    greedy_ids, gstats = decode_dataset(
        model, best_params, test_feats, mode="greedy", max_symbols_per_step=5
    )
    greedy_hyps = [tokenizer.decode(ids) for ids in greedy_ids]
    g_cer = compute_cer(test_refs, greedy_hyps)
    g_wer = compute_wer(test_refs, greedy_hyps)
    print(
        f"\n[LibriSpeech {args.test_split} - TDT Greedy] "
        f"CER={g_cer.error_rate * 100:.2f}% | WER={g_wer.error_rate * 100:.2f}% | "
        f"frames/step={gstats.get('frames_per_step', 0.0):.2f}",
        flush=True,
    )

    beam_ids, _ = decode_dataset(
        model,
        best_params,
        test_feats,
        mode="beam",
        beam_size=args.beam_size,
        max_symbols_per_step=5,
    )
    beam_hyps = [tokenizer.decode(ids) for ids in beam_ids]
    b_cer = compute_cer(test_refs, beam_hyps)
    b_wer = compute_wer(test_refs, beam_hyps)
    print(
        f"[LibriSpeech {args.test_split} - TDT Beam (beam_size={args.beam_size})] "
        f"CER={b_cer.error_rate * 100:.2f}% | WER={b_wer.error_rate * 100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
