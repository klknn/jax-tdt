"""Train a Transformer + Stateless Predictor TDT model on LibriSpeech with SentencePiece."""

from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread oversubscription inside multithreaded pygrain loading
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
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

from jax_tdt.checkpoint import load_train_state, save_checkpoint, save_train_state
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
from jax_tdt.tensorboard import TensorBoardLogger
from jax_tdt.tokenizer import SentencePieceTokenizer
from jax_tdt.types import Array, Float, Int, PRNGKeyArray, PyTree, typechecked


def count_parameters(params: PyTree) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def build_grad_and_update_fns(
    model: TDTModel,
    optimizer: optax.GradientTransformation,
    feature_augment: FeatureAugmentProtocol,
    sigma: float,
    fastemit_lambda: float,
    ema_decay: float,
    grad_accum: int,
):
    @jax.jit
    def init_accum(params: PyTree) -> tuple[Float[Array, ""], PyTree]:
        return jnp.float32(0.0), jax.tree_util.tree_map(jnp.zeros_like, params)

    @jax.jit
    @typechecked
    def accum_loss_and_grads(
        accum_loss: Float[Array, ""],
        accum_grads: PyTree,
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
                hat=model.hat,
            )
            return jnp.mean(per_ex)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        new_accum_loss = accum_loss + loss
        new_accum_grads = jax.tree_util.tree_map(jnp.add, accum_grads, grads)
        return new_accum_loss, new_accum_grads

    @jax.jit
    def apply_accum_grads(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        accum_loss: Float[Array, ""],
        accum_grads: PyTree,
        step: Int[Array, ""],
    ) -> tuple[PyTree, PyTree, optax.OptState, Float[Array, ""], Float[Array, ""]]:
        inv_accum = jnp.float32(1.0 / float(grad_accum))
        mean_loss = accum_loss * inv_accum
        mean_grads = jax.tree_util.tree_map(lambda g: g * inv_accum, accum_grads)
        grad_norm = optax.global_norm(mean_grads)
        updates, new_opt_state = optimizer.update(mean_grads, opt_state, params)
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
        return new_params, new_ema_params, new_opt_state, mean_loss, grad_norm

    @jax.jit
    @typechecked
    def single_train_step(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        targets: Int[Array, "batch target"],
        target_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
        step: Int[Array, ""],
    ) -> tuple[PyTree, PyTree, optax.OptState, Float[Array, ""], Float[Array, ""]]:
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
                hat=model.hat,
            )
            return jnp.mean(per_ex)

        loss, grads = jax.value_and_grad(loss_fn)(params)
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
        return new_params, new_ema_params, new_opt_state, loss, grad_norm

    return init_accum, accum_loss_and_grads, apply_accum_grads, single_train_step


def _extract_eval_feats(
    records: list[LibriSpeechRecord],
    extractor: LogMelFeatureExtractor,
    max_utts: int | None = None,
) -> tuple[list[np.ndarray], list[str], float]:
    subset = records[:max_utts] if max_utts is not None else records
    feats_list: list[np.ndarray] = []
    refs: list[str] = []
    total_audio_sec = 0.0
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        feats_list.append(extractor(wav))
        refs.append(rec.text)
        total_audio_sec += rec.duration_sec
    return feats_list, refs, total_audio_sec


def _append_history(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Transformer + Stateless Predictor TDT on LibriSpeech with SentencePiece"
    )
    parser.add_argument("--data-dir", type=str, default="data/librispeech")
    parser.add_argument("--save-dir", type=str, default="checkpoints_librispeech")
    parser.add_argument("--train-splits", type=str, nargs="+", default=["train-clean-100"])
    parser.add_argument("--dev-split", type=str, default="dev-clean")
    parser.add_argument(
        "--extra-dev-split",
        type=str,
        default=None,
        help="Optional second dev split (e.g. dev-other) to monitor during training",
    )
    parser.add_argument("--test-split", type=str, default="test-clean")
    parser.add_argument("--spm-vocab-size", type=int, default=512)
    parser.add_argument("--spm-type", type=str, default="bpe", choices=["bpe", "unigram"])
    parser.add_argument("--max-duration-sec", type=float, default=16.7)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument(
        "--bucket-sort",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Group similarly-sized utterances into batches with jitter each epoch",
    )
    parser.add_argument("--worker-count", type=int, default=0)
    parser.add_argument(
        "--read-threads",
        type=int,
        default=8,
        help="pygrain ReadOptions threads for zero-IPC parallel FLAC/fbank loading when worker-count=0",
    )
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--fastemit-lambda", type=float, default=0.0)
    parser.add_argument("--durations", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--encoder-type",
        type=str,
        default="transformer",
        choices=["transformer", "conformer"],
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--conv-kernel-size", type=int, default=15)
    parser.add_argument(
        "--subsampling-factor",
        type=int,
        default=4,
        choices=[4, 8],
        help="Conv2D subsampling factor: 4 (40ms/frame) or 8 (80ms/frame FastConformer-style)",
    )
    parser.add_argument(
        "--rope",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use RoPE positional embeddings (pass --no-rope for NoPE)",
    )
    parser.add_argument(
        "--compute-dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16"],
        help="Compute precision (master weights and TDT loss stay float32)",
    )
    parser.add_argument(
        "--matmul-precision",
        type=str,
        default="default",
        choices=["default", "tensorfloat32", "highest"],
        help="JAX default matmul precision (tensorfloat32 speeds up float32 matmuls on Ampere+)",
    )
    parser.add_argument(
        "--xla-cache-dir",
        type=str,
        default=".cache/jax_xla",
        help="Persistent XLA compilation cache directory (set empty string to disable)",
    )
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
    parser.add_argument(
        "--predictor-type",
        type=str,
        default="stateless",
        choices=["stateless", "v2_embed", "lstm", "local_transformer"],
    )
    parser.add_argument("--pred-embed-dim", type=int, default=128)
    parser.add_argument("--pred-context-size", type=int, default=2)
    parser.add_argument("--pred-hidden-dim", type=int, default=320)
    parser.add_argument("--pred-num-layers", type=int, default=2)
    parser.add_argument("--pred-num-heads", type=int, default=4)
    parser.add_argument("--pred-d-ff", type=int, default=512)
    parser.add_argument("--pred-left-context", type=int, default=8)
    parser.add_argument("--joint-dim", type=int, default=320)
    parser.add_argument(
        "--hat",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use Hybrid Autoregressive Transducer (HAT) factorization (sigmoid blank + softmax labels)",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument(
        "--eval-every-updates",
        type=int,
        default=0,
        help="If > 0, also run dev eval & best-checkpoint save every N optimizer updates (useful for 960h)",
    )
    parser.add_argument("--eval-max-utts", type=int, default=200)
    parser.add_argument(
        "--test-max-utts",
        type=int,
        default=None,
        help="Max utterances for final test evaluation (default: full test split)",
    )
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume from save_dir/train_state.msgpack if present",
    )
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write TensorBoard scalars & sample predictions to save_dir/tb",
    )
    parser.add_argument(
        "--tb-log-every",
        type=int,
        default=25,
        help="Log train loss/lr/grad_norm to TensorBoard every N optimizer updates",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.xla_cache_dir:
        cache_path = Path(args.xla_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_path.resolve()))
    if args.matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)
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
    extra_dev_records: list[LibriSpeechRecord] | None = None
    if args.extra_dev_split:
        extra_dev_dir = download_librispeech_split(args.extra_dev_split, args.data_dir)
        extra_dev_records = parse_librispeech_split(extra_dev_dir, max_duration_sec=None)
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
        bucket_sort=args.bucket_sort,
        drop_last=True,
        speed_factors=(0.9, 1.0, 1.1),
        seed=args.seed,
        time_buckets=(768, 1280, 1600, 1920),
        target_buckets=(80, 112, 144),
        worker_count=args.worker_count,
        read_threads=args.read_threads,
    )

    model_cfg = TDTConfig(
        vocab_size=tokenizer.vocab_size,
        blank_id=tokenizer.blank_id,
        durations=tuple(args.durations),
        encoder_type=args.encoder_type,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        conv_channels=args.conv_channels,
        conv_kernel_size=args.conv_kernel_size,
        subsampling_factor=args.subsampling_factor,
        encoder_dropout=args.dropout,
        causal=args.causal,
        left_context=args.left_context,
        right_context=args.right_context,
        use_rope=args.rope,
        predictor_type=args.predictor_type,
        pred_embed_dim=args.pred_embed_dim,
        pred_context_size=args.pred_context_size,
        pred_hidden_dim=args.pred_hidden_dim,
        pred_num_layers=args.pred_num_layers,
        pred_num_heads=args.pred_num_heads,
        pred_d_ff=args.pred_d_ff,
        pred_left_context=args.pred_left_context,
        pred_dropout=args.dropout,
        joint_dim=args.joint_dim,
        joint_dropout=args.dropout,
        hat=args.hat,
        compute_dtype=args.compute_dtype,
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
        f"{model_cfg.predictor_type} predictor={pred_params:,} | "
        f"encoder={model_cfg.encoder_type} ({model_cfg.subsampling_factor}x, {model_cfg.compute_dtype}, "
        f"pos={'RoPE' if model_cfg.use_rope else 'NoPE'}, "
        f"hat={model_cfg.hat}), "
        f"streaming causal={model_cfg.causal}, "
        f"left_context={model_cfg.left_context}, right_context={model_cfg.right_context}",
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

    best_dev_wer = float("inf")
    global_update = 0
    start_epoch = 1

    state_path = save_dir / "train_state.msgpack"
    if args.resume and state_path.exists():
        params, ema_params, opt_state, rng, state_meta = load_train_state(
            state_path, params, ema_params, opt_state, rng
        )
        start_epoch = int(state_meta["epoch"]) + 1
        global_update = int(state_meta["global_update"])
        best_dev_wer = float(state_meta["best_metric"])
        # Advance dataloader epoch counter to match resumed epoch seed
        train_loader._epoch = start_epoch - 1
        print(
            f"Resumed training state from {state_path} | "
            f"start_epoch={start_epoch}/{args.epochs}, "
            f"global_update={global_update}, best_dev_wer={best_dev_wer:.2f}%",
            flush=True,
        )

    init_accum, accum_loss_and_grads, apply_accum_grads, single_train_step = build_grad_and_update_fns(
        model=model,
        optimizer=optimizer,
        feature_augment=feature_augment,
        sigma=args.sigma,
        fastemit_lambda=args.fastemit_lambda,
        ema_decay=args.ema_decay,
        grad_accum=args.grad_accum,
    )

    dev_feats, dev_refs, _ = _extract_eval_feats(
        dev_records, extractor, max_utts=args.eval_max_utts
    )
    extra_dev_feats: list[np.ndarray] | None = None
    extra_dev_refs: list[str] | None = None
    if extra_dev_records is not None:
        extra_dev_feats, extra_dev_refs, _ = _extract_eval_feats(
            extra_dev_records, extractor, max_utts=args.eval_max_utts
        )
    history_path = save_dir / "history.jsonl"
    tb_logger = TensorBoardLogger(save_dir / "tb" if args.tensorboard else None)

    def _run_dev_eval(
        eval_epoch: int, eval_update: int
    ) -> tuple[float, float, float, dict[str, float], list[str], dict[str, float]]:
        pred_ids, gstats = decode_dataset(
            model, ema_params, dev_feats, mode="greedy", max_symbols_per_step=5
        )
        dev_hyps = [tokenizer.decode(ids) for ids in pred_ids]
        dev_cer = compute_cer(dev_refs, dev_hyps).error_rate * 100.0
        dev_wer = compute_wer(dev_refs, dev_hyps).error_rate * 100.0
        fps = gstats.get("frames_per_step", 0.0)
        dur_dist = {
            str(d): float(gstats.get(f"dur_{d}_frac", 0.0)) for d in model.durations
        }

        extra_metrics: dict[str, float] = {}
        if extra_dev_feats is not None and extra_dev_refs is not None and args.extra_dev_split:
            e_ids, e_stats = decode_dataset(
                model, ema_params, extra_dev_feats, mode="greedy", max_symbols_per_step=5
            )
            e_hyps = [tokenizer.decode(ids) for ids in e_ids]
            e_cer = compute_cer(extra_dev_refs, e_hyps).error_rate * 100.0
            e_wer = compute_wer(extra_dev_refs, e_hyps).error_rate * 100.0
            e_fps = e_stats.get("frames_per_step", 0.0)
            tag_prefix = args.extra_dev_split.replace("-", "_")
            extra_metrics[f"{tag_prefix}_cer"] = e_cer
            extra_metrics[f"{tag_prefix}_wer"] = e_wer
            extra_metrics[f"{tag_prefix}_fps"] = e_fps
            tb_logger.add_scalar(f"eval/{tag_prefix}_cer_pct", e_cer, eval_update)
            tb_logger.add_scalar(f"eval/{tag_prefix}_wer_pct", e_wer, eval_update)
            tb_logger.add_scalar(f"eval/{tag_prefix}_frames_per_step", e_fps, eval_update)

        sample_lines = [
            f"- **REF:** `{dev_refs[i]}`  \n  **HYP:** `{dev_hyps[i]}`"
            for i in range(min(5, len(dev_refs)))
        ]
        tb_logger.add_text("eval/dev_samples", "\n\n".join(sample_lines), eval_update)
        return dev_cer, dev_wer, fps, dur_dist, dev_hyps, extra_metrics

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        update_losses: list[float] = []
        gnorms: list[float] = []
        pending_losses: list[Array] = []
        pending_gnorms: list[Array] = []
        accum_loss, accum_grads = init_accum(params)
        accum_count = 0

        def _flush_pending_metrics() -> tuple[float, float]:
            if not pending_losses:
                return (
                    update_losses[-1] if update_losses else 0.0,
                    gnorms[-1] if gnorms else 0.0,
                )
            vals_l = [float(x) for x in jax.device_get(pending_losses)]
            vals_g = [float(x) for x in jax.device_get(pending_gnorms)]
            update_losses.extend(vals_l)
            gnorms.extend(vals_g)
            pending_losses.clear()
            pending_gnorms.clear()
            return vals_l[-1], vals_g[-1]

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            mean_u_loss: Array | None = None
            gnorm: Array | None = None
            if args.grad_accum == 1:
                params, ema_params, opt_state, mean_u_loss, gnorm = single_train_step(
                    params,
                    ema_params,
                    opt_state,
                    jnp.asarray(batch.feats),
                    jnp.asarray(batch.feat_lengths),
                    jnp.asarray(batch.targets),
                    jnp.asarray(batch.target_lengths),
                    step_rng,
                    jnp.int32(global_update),
                )
            else:
                accum_loss, accum_grads = accum_loss_and_grads(
                    accum_loss,
                    accum_grads,
                    params,
                    jnp.asarray(batch.feats),
                    jnp.asarray(batch.feat_lengths),
                    jnp.asarray(batch.targets),
                    jnp.asarray(batch.target_lengths),
                    step_rng,
                )
                accum_count += 1
                if accum_count == args.grad_accum:
                    params, ema_params, opt_state, mean_u_loss, gnorm = apply_accum_grads(
                        params,
                        ema_params,
                        opt_state,
                        accum_loss,
                        accum_grads,
                        jnp.int32(global_update),
                    )
                    accum_loss, accum_grads = init_accum(params)
                    accum_count = 0

            if mean_u_loss is not None and gnorm is not None:
                pending_losses.append(mean_u_loss)
                pending_gnorms.append(gnorm)
                global_update += 1

                need_tb = tb_logger.enabled and (global_update % args.tb_log_every == 0)
                need_log = global_update % 200 == 0
                need_eval = (
                    args.eval_every_updates > 0
                    and global_update % args.eval_every_updates == 0
                )

                if need_tb or need_log or need_eval:
                    loss_val, gnorm_val = _flush_pending_metrics()
                    if need_tb:
                        cur_lr_tb = float(np.asarray(schedule(global_update)))
                        tb_logger.log_train_step(
                            step=global_update,
                            loss=loss_val,
                            grad_norm=gnorm_val,
                            lr=cur_lr_tb,
                        )
                        tb_logger.flush()

                    if need_log:
                        recent_loss = float(np.mean(update_losses[-200:]))
                        cur_lr_mid = float(np.asarray(schedule(global_update)))
                        elapsed = time.time() - ep_t0
                        print(
                            f"  [Epoch {epoch:3d} | upd {global_update:5d}/{total_updates} | {elapsed:5.1f}s] "
                            f"lr={cur_lr_mid:.2e} | loss={recent_loss:6.2f} | gnorm={gnorm_val:5.2f}",
                            flush=True,
                        )

                    if need_eval:
                        dev_cer, dev_wer, fps, dur_dist, _, extra_metrics = _run_dev_eval(
                            epoch, global_update
                        )
                        cur_lr_mid = float(np.asarray(schedule(global_update)))
                        recent_loss = float(np.mean(update_losses[-200:]))
                        improved = ""
                        if dev_wer < best_dev_wer:
                            best_dev_wer = dev_wer
                            save_checkpoint(
                                save_dir / "best.msgpack",
                                ema_params,
                                model_cfg,
                                feature_cfg,
                                {
                                    "epoch": epoch,
                                    "global_update": global_update,
                                    "dev_greedy_cer": dev_cer,
                                    "dev_greedy_wer": dev_wer,
                                    "frames_per_step": fps,
                                    **extra_metrics,
                                },
                                spm_model_path=spm_model_path,
                            )
                            improved = " *BEST*"
                        tb_logger.add_scalar("eval/dev_cer_pct", dev_cer, global_update)
                        tb_logger.add_scalar("eval/dev_wer_pct", dev_wer, global_update)
                        tb_logger.add_scalar("eval/frames_per_step", fps, global_update)
                        for dk, frac in dur_dist.items():
                            tb_logger.add_scalar(
                                f"eval/dur_{dk}_pct", frac * 100.0, global_update
                            )
                        tb_logger.flush()
                        extra_str = ""
                        if args.extra_dev_split:
                            tp = args.extra_dev_split.replace("-", "_")
                            extra_str = (
                                f" | {args.extra_dev_split}_CER={extra_metrics[f'{tp}_cer']:5.2f}%"
                                f" WER={extra_metrics[f'{tp}_wer']:5.2f}%"
                            )
                        print(
                            f"  [EVAL Epoch {epoch:3d} | upd {global_update:5d}/{total_updates}] "
                            f"lr={cur_lr_mid:.2e} | loss={recent_loss:6.2f} | "
                            f"dev_CER={dev_cer:5.2f}% | dev_WER={dev_wer:5.2f}% | "
                            f"fps={fps:.2f}{extra_str}{improved}",
                            flush=True,
                        )
                        _append_history(
                            history_path,
                            {
                                "epoch": epoch,
                                "global_update": global_update,
                                "mid_epoch": True,
                                "lr": cur_lr_mid,
                                "train_loss": recent_loss,
                                "dev_greedy_cer": dev_cer,
                                "dev_greedy_wer": dev_wer,
                                "frames_per_step": fps,
                                "duration_distribution": dur_dist,
                                **extra_metrics,
                            },
                        )

        _flush_pending_metrics()
        ep_sec = time.time() - ep_t0
        mean_loss = float(np.mean(update_losses)) if update_losses else 0.0
        mean_gnorm = float(np.mean(gnorms)) if gnorms else 0.0
        cur_lr = float(np.asarray(schedule(global_update)))

        hist_entry: dict[str, Any] = {
            "epoch": epoch,
            "global_update": global_update,
            "epoch_sec": round(ep_sec, 2),
            "lr": cur_lr,
            "train_loss": mean_loss,
            "grad_norm": mean_gnorm,
        }

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if should_eval:
            dev_cer, dev_wer, fps, dur_dist, _, extra_metrics = _run_dev_eval(
                epoch, global_update
            )

            hist_entry.update(
                {
                    "dev_greedy_cer": dev_cer,
                    "dev_greedy_wer": dev_wer,
                    "frames_per_step": fps,
                    "duration_distribution": dur_dist,
                    **extra_metrics,
                }
            )

            improved = ""
            if dev_wer < best_dev_wer:
                best_dev_wer = dev_wer
                save_checkpoint(
                    save_dir / "best.msgpack",
                    ema_params,
                    model_cfg,
                    feature_cfg,
                    {
                        "epoch": epoch,
                        "global_update": global_update,
                        "dev_greedy_cer": dev_cer,
                        "dev_greedy_wer": dev_wer,
                        "frames_per_step": fps,
                        **extra_metrics,
                    },
                    spm_model_path=spm_model_path,
                )
                improved = " *BEST*"

            dur_str = ", ".join(
                f"d={d}:{dur_dist[str(d)] * 100:.0f}%" for d in model.durations
            )
            tb_logger.log_epoch(
                step=global_update,
                epoch=epoch,
                epoch_sec=ep_sec,
                train_loss=mean_loss,
                grad_norm=mean_gnorm,
                lr=cur_lr,
                dev_cer_pct=dev_cer,
                dev_wer_pct=dev_wer,
                frames_per_step=fps,
                duration_distribution=dur_dist,
            )
            tb_logger.flush()
            extra_str = ""
            if args.extra_dev_split:
                tp = args.extra_dev_split.replace("-", "_")
                extra_str = (
                    f" | {args.extra_dev_split}_CER={extra_metrics[f'{tp}_cer']:5.2f}%"
                    f" WER={extra_metrics[f'{tp}_wer']:5.2f}%"
                )
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:5.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_loss:6.2f} | "
                f"gnorm={mean_gnorm:5.2f} | dev_CER={dev_cer:5.2f}% | "
                f"dev_WER={dev_wer:5.2f}% | frames/step={fps:.2f} [{dur_str}]{extra_str}{improved}",
                flush=True,
            )
        else:
            tb_logger.log_epoch(
                step=global_update,
                epoch=epoch,
                epoch_sec=ep_sec,
                train_loss=mean_loss,
                grad_norm=mean_gnorm,
                lr=cur_lr,
            )
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:5.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_loss:6.2f} | gnorm={mean_gnorm:5.2f}",
                flush=True,
            )

        # Persist latest EMA weights and full resumable state every epoch
        save_checkpoint(
            save_dir / "last.msgpack",
            ema_params,
            model_cfg,
            feature_cfg,
            {
                "epoch": epoch,
                "global_update": global_update,
                "best_dev_wer": best_dev_wer,
            },
            spm_model_path=spm_model_path,
        )
        save_train_state(
            state_path,
            params=params,
            ema_params=ema_params,
            opt_state=opt_state,
            rng=rng,
            epoch=epoch,
            global_update=global_update,
            best_metric=best_dev_wer,
        )
        _append_history(history_path, hist_entry)

    # Final evaluation on test split
    best_path = save_dir / "best.msgpack"
    if not best_path.exists():
        best_path = save_dir / "last.msgpack"
    with open(best_path, "rb") as f:
        best_params = serialization.from_bytes(params, f.read())

    test_feats, test_refs, test_audio_sec = _extract_eval_feats(
        test_records, extractor, max_utts=args.test_max_utts
    )
    t_g = time.time()
    greedy_ids, gstats = decode_dataset(
        model, best_params, test_feats, mode="greedy", max_symbols_per_step=5
    )
    g_sec = time.time() - t_g
    greedy_hyps = [tokenizer.decode(ids) for ids in greedy_ids]
    g_cer = compute_cer(test_refs, greedy_hyps)
    g_wer = compute_wer(test_refs, greedy_hyps)
    g_fps = gstats.get("frames_per_step", 0.0)
    g_dur_dist = {
        str(d): float(gstats.get(f"dur_{d}_frac", 0.0)) for d in model.durations
    }
    print(
        f"\n[LibriSpeech {args.test_split} ({len(test_refs)} utts) - TDT Greedy "
        f"({g_sec:.1f}s, RTF={g_sec / max(test_audio_sec, 1e-6):.4f})] "
        f"CER={g_cer.error_rate * 100:.2f}% | WER={g_wer.error_rate * 100:.2f}% | "
        f"frames/step={g_fps:.2f}",
        flush=True,
    )
    dur_summary = ", ".join(
        f"d={d}: {g_dur_dist[str(d)] * 100:.1f}%" for d in model.durations
    )
    print(f"  Duration distribution (greedy): {dur_summary}", flush=True)

    t_b = time.time()
    beam_ids, _ = decode_dataset(
        model,
        best_params,
        test_feats,
        mode="beam",
        beam_size=args.beam_size,
        max_symbols_per_step=5,
    )
    b_sec = time.time() - t_b
    beam_hyps = [tokenizer.decode(ids) for ids in beam_ids]
    b_cer = compute_cer(test_refs, beam_hyps)
    b_wer = compute_wer(test_refs, beam_hyps)
    print(
        f"[LibriSpeech {args.test_split} ({len(test_refs)} utts) - TDT Beam "
        f"(beam_size={args.beam_size}, {b_sec:.1f}s, "
        f"RTF={b_sec / max(test_audio_sec, 1e-6):.4f})] "
        f"CER={b_cer.error_rate * 100:.2f}% | WER={b_wer.error_rate * 100:.2f}%",
        flush=True,
    )

    eval_summary = {
        "checkpoint": str(best_path),
        "test_split": args.test_split,
        "num_utts": len(test_refs),
        "audio_sec": test_audio_sec,
        "greedy": {
            "cer_pct": g_cer.error_rate * 100.0,
            "wer_pct": g_wer.error_rate * 100.0,
            "frames_per_step": g_fps,
            "duration_distribution": g_dur_dist,
            "decode_sec": g_sec,
            "rtf": g_sec / max(test_audio_sec, 1e-6),
        },
        "beam": {
            "beam_size": args.beam_size,
            "cer_pct": b_cer.error_rate * 100.0,
            "wer_pct": b_wer.error_rate * 100.0,
            "decode_sec": b_sec,
            "rtf": b_sec / max(test_audio_sec, 1e-6),
        },
    }
    with open(save_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    tb_logger.log_split_eval(
        step=global_update,
        split=args.test_split,
        greedy=eval_summary["greedy"],
        beam=eval_summary["beam"],
    )
    tb_logger.close()


if __name__ == "__main__":
    main()
