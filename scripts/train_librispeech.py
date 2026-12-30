"""Train a streaming or offline TDT / HAT-TDT model on LibriSpeech with SentencePiece."""

from __future__ import annotations

import os

# Avoid OpenBLAS/OMP thread oversubscription inside multithreaded pygrain loading
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import time
from typing import Any, cast

import flax.serialization as serialization
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree, jaxtyped
import numpy as np
import optax
import soundfile as sf
from typeguard import typechecked

from jax_tdt.checkpoint import (
    load_train_state,
    save_checkpoint,
    save_train_state,
)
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
from jax_tdt.optim import OptimConfig, build_optimizer, resolve_schedule_steps
from jax_tdt.protocols import FeatureAugment
from jax_tdt.tensorboard import TensorBoardLogger
from jax_tdt.tokenizer import SentencePieceTokenizer
from jax_tdt.train_utils import (
    append_jsonl,
    configure_jax,
    count_parameters,
    load_librispeech_splits,
    update_ema,
)


def build_grad_and_update_fns(
    model: TDTModel,
    optimizer: optax.GradientTransformation,
    feature_augment: FeatureAugment,
    sigma: float,
    fastemit_lambda: float,
    ema_decay: float,
    grad_accum: int,
    freeze_encoder_steps: int = 0,
    encoder_lr_scale: float = 1.0,
):
    def _batch_loss_and_grads(
        params: PyTree,
        feats: Array,
        feat_lengths: Array,
        targets: Array,
        target_lengths: Array,
        rng: PRNGKeyArray,
    ) -> tuple[Array, PyTree]:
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
            return jnp.mean(
                tdt_loss(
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
            )

        return jax.value_and_grad(loss_fn)(params)

    def _apply_step(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        grads: PyTree,
        loss: Array,
        step: Int[Array, ""],
    ) -> tuple[
        PyTree, PyTree, optax.OptState, Float[Array, ""], Float[Array, ""]
    ]:
        if freeze_encoder_steps > 0:
            enc_frozen = step < jnp.int32(freeze_encoder_steps)
            grads = dict(cast(dict[str, Any], grads))
            grads["encoder"] = jax.tree_util.tree_map(
                lambda g: jnp.where(enc_frozen, jnp.zeros_like(g), g),
                grads["encoder"],
            )
        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        if freeze_encoder_steps > 0 or encoder_lr_scale != 1.0:
            enc_scale = (
                jnp.where(
                    step < jnp.int32(freeze_encoder_steps),
                    jnp.float32(0.0),
                    jnp.float32(encoder_lr_scale),
                )
                if freeze_encoder_steps > 0
                else jnp.float32(encoder_lr_scale)
            )
            updates = dict(cast(dict[str, Any], updates))
            updates["encoder"] = jax.tree_util.tree_map(
                lambda u: u * enc_scale, updates["encoder"]
            )
        new_params = optax.apply_updates(params, updates)
        new_ema = update_ema(ema_params, new_params, step, ema_decay)
        return new_params, new_ema, new_opt_state, loss, grad_norm

    @jax.jit
    def init_accum(params: PyTree) -> tuple[Float[Array, ""], PyTree]:
        return jnp.float32(0.0), jax.tree_util.tree_map(jnp.zeros_like, params)

    @jax.jit
    @jaxtyped(typechecker=typechecked)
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
        loss, grads = _batch_loss_and_grads(
            params, feats, feat_lengths, targets, target_lengths, rng
        )
        return accum_loss + loss, jax.tree_util.tree_map(
            jnp.add, accum_grads, grads
        )

    @jax.jit
    def apply_accum_grads(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        accum_loss: Float[Array, ""],
        accum_grads: PyTree,
        step: Int[Array, ""],
    ) -> tuple[
        PyTree, PyTree, optax.OptState, Float[Array, ""], Float[Array, ""]
    ]:
        inv = jnp.float32(1.0 / float(grad_accum))
        mean_grads = jax.tree_util.tree_map(lambda g: g * inv, accum_grads)
        return _apply_step(
            params, ema_params, opt_state, mean_grads, accum_loss * inv, step
        )

    @jax.jit
    @jaxtyped(typechecker=typechecked)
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
    ) -> tuple[
        PyTree, PyTree, optax.OptState, Float[Array, ""], Float[Array, ""]
    ]:
        loss, grads = _batch_loss_and_grads(
            params, feats, feat_lengths, targets, target_lengths, rng
        )
        return _apply_step(params, ema_params, opt_state, grads, loss, step)

    return (
        init_accum,
        accum_loss_and_grads,
        apply_accum_grads,
        single_train_step,
    )


def _extract_eval_feats(
    records: list[LibriSpeechRecord],
    extractor: LogMelFeatureExtractor,
    max_utts: int | None = None,
) -> tuple[list[np.ndarray], list[str], float]:
    subset = records[:max_utts] if max_utts is not None else records
    feats_list: list[np.ndarray] = []
    refs: list[str] = []
    total_sec = 0.0
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        feats_list.append(extractor(wav.mean(axis=-1) if wav.ndim > 1 else wav))
        refs.append(rec.text)
        total_sec += rec.duration_sec
    return feats_list, refs, total_sec


def _eval_split(
    model: TDTModel,
    params: PyTree,
    tokenizer: SentencePieceTokenizer,
    feats: list[np.ndarray],
    refs: list[str],
    audio_sec: float,
    *,
    mode: str,
    beam_size: int = 8,
) -> tuple[dict[str, Any], list[str]]:
    t0 = time.time()
    pred_ids, stats = decode_dataset(
        model,
        params,
        feats,
        mode=mode,
        beam_size=beam_size,
        max_symbols_per_step=5,
    )
    sec = time.time() - t0
    hyps = [tokenizer.decode(ids) for ids in pred_ids]
    result: dict[str, Any] = {
        "cer_pct": compute_cer(refs, hyps).error_rate * 100.0,
        "wer_pct": compute_wer(refs, hyps).error_rate * 100.0,
        "decode_sec": sec,
        "rtf": sec / max(audio_sec, 1e-6),
    }
    if mode == "greedy":
        result["frames_per_step"] = float(stats.get("frames_per_step", 0.0))
        result["duration_distribution"] = {
            str(d): float(stats.get(f"dur_{d}_frac", 0.0))
            for d in model.durations
        }
    else:
        result["beam_size"] = beam_size
    return result, hyps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train streaming/offline TDT on LibriSpeech with SentencePiece"
    )
    p.add_argument("--data-dir", type=str, default="data/librispeech")
    p.add_argument("--save-dir", type=str, default="checkpoints_librispeech")
    p.add_argument(
        "--train-splits", type=str, nargs="+", default=["train-clean-100"]
    )
    p.add_argument("--dev-split", type=str, default="dev-clean")
    p.add_argument("--extra-dev-split", type=str, default=None)
    p.add_argument("--test-split", type=str, default="test-clean")
    p.add_argument("--spm-vocab-size", type=int, default=512)
    p.add_argument(
        "--spm-type", type=str, default="bpe", choices=["bpe", "unigram"]
    )
    p.add_argument("--max-duration-sec", type=float, default=16.7)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Step-based training budget (overrides --epochs)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument(
        "--bucket-sort", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--worker-count", type=int, default=0)
    p.add_argument("--read-threads", type=int, default=8)
    p.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "rmspropw", "muon", "ademamix", "lion"],
    )
    p.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "wsd", "inv_sqrt"],
    )
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--end-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--wd-mask-2d", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Step-based warmup (overrides --warmup-ratio)",
    )
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument(
        "--decay-steps",
        type=int,
        default=None,
        help="Step-based WSD cooldown (overrides --decay-ratio)",
    )
    p.add_argument("--decay-ratio", type=float, default=0.20)
    p.add_argument(
        "--wsd-decay",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "sqrt"],
    )
    p.add_argument("--b1", type=float, default=0.9)
    p.add_argument("--b2", type=float, default=0.98)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument(
        "--momentum",
        type=float,
        default=0.0,
        help="RMSPropW normalized EMA momentum (0=pure RMSPropW)",
    )
    p.add_argument(
        "--nesterov", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--muon-beta", type=float, default=0.95)
    p.add_argument("--muon-consistent-rms", type=float, default=0.2)
    p.add_argument("--adam-lr-ratio", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--fastemit-lambda", type=float, default=0.0)
    p.add_argument("--durations", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--encoder-type",
        type=str,
        default="transformer",
        choices=["transformer", "conformer"],
    )
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--conv-channels", type=int, default=64)
    p.add_argument("--conv-kernel-size", type=int, default=15)
    p.add_argument("--subsampling-factor", type=int, default=4, choices=[4, 8])
    p.add_argument(
        "--rope", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--scan-layers", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument(
        "--remat", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument(
        "--compute-dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16"],
    )
    p.add_argument(
        "--matmul-precision",
        type=str,
        default="default",
        choices=["default", "tensorfloat32", "highest"],
    )
    p.add_argument("--xla-cache-dir", type=str, default=".cache/jax_xla")
    p.add_argument(
        "--causal", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--left-context", type=int, default=64)
    p.add_argument("--right-context", type=int, default=None)
    p.add_argument(
        "--predictor-type",
        type=str,
        default="stateless",
        choices=["stateless", "v2_embed", "lstm", "local_transformer"],
    )
    p.add_argument("--pred-embed-dim", type=int, default=128)
    p.add_argument("--pred-context-size", type=int, default=2)
    p.add_argument("--pred-hidden-dim", type=int, default=320)
    p.add_argument("--pred-num-layers", type=int, default=2)
    p.add_argument("--pred-num-heads", type=int, default=4)
    p.add_argument("--pred-d-ff", type=int, default=512)
    p.add_argument("--pred-left-context", type=int, default=8)
    p.add_argument("--joint-dim", type=int, default=320)
    p.add_argument(
        "--hat", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-every-updates", type=int, default=0)
    p.add_argument("--eval-max-utts", type=int, default=200)
    p.add_argument("--test-max-utts", type=int, default=None)
    p.add_argument("--beam-size", type=int, default=8)
    p.add_argument(
        "--init-encoder",
        type=str,
        default=None,
        help="Path to pretrained encoder .msgpack (e.g. from scripts/pretrain_bestrq.py) for fine-tuning",
    )
    p.add_argument(
        "--freeze-encoder-steps",
        type=int,
        default=0,
        help="Freeze encoder parameters for the first N update steps during fine-tuning",
    )
    p.add_argument(
        "--encoder-lr-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to encoder parameter updates during fine-tuning",
    )
    p.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument(
        "--tensorboard", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--tb-log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_jax(args.xla_cache_dir, args.matmul_precision)
    print(f"JAX devices: {jax.devices()}", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_librispeech_splits(
        args.train_splits, args.data_dir, max_duration_sec=args.max_duration_sec
    )
    dev_records = parse_librispeech_split(
        download_librispeech_split(args.dev_split, args.data_dir), None
    )
    extra_dev_records = (
        parse_librispeech_split(
            download_librispeech_split(args.extra_dev_split, args.data_dir),
            None,
        )
        if args.extra_dev_split
        else None
    )
    test_records = parse_librispeech_split(
        download_librispeech_split(args.test_split, args.data_dir), None
    )
    print(
        f"LibriSpeech loaded | train={len(train_records)} ({sum(r.duration_sec for r in train_records) / 3600.0:.1f}h), "
        f"dev={len(dev_records)}, test={len(test_records)}",
        flush=True,
    )

    spm_prefix = save_dir / f"spm_{args.spm_type}_{args.spm_vocab_size}"
    spm_model_path = spm_prefix.with_suffix(".model")
    tokenizer = (
        SentencePieceTokenizer(spm_model_path)
        if spm_model_path.exists()
        else SentencePieceTokenizer.train(
            (r.text for r in train_records),
            model_prefix=spm_prefix,
            vocab_size=args.spm_vocab_size,
            model_type=args.spm_type,
        )
    )
    print(
        f"SentencePiece tokenizer ready: {spm_model_path} (vocab_size={tokenizer.vocab_size} incl. blank=0)",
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
        scan_layers=args.scan_layers,
        remat=args.remat,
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

    rng, init_rng = jax.random.split(jax.random.PRNGKey(args.seed))
    params = model.init(
        init_rng,
        jnp.zeros((2, 64, extractor.feature_dim), dtype=jnp.float32),
        jnp.array([64, 48], dtype=jnp.int32),
        jnp.ones((2, 8), dtype=jnp.int32),
        deterministic=True,
    )["params"]
    if args.init_encoder:
        init_enc_path = Path(args.init_encoder)
        with open(init_enc_path, "rb") as f:
            loaded_enc = serialization.from_bytes(params["encoder"], f.read())
        params = {**params, "encoder": loaded_enc}
        print(
            f"Loaded pretrained encoder from {init_enc_path} "
            f"(freeze_steps={args.freeze_encoder_steps}, encoder_lr_scale={args.encoder_lr_scale})",
            flush=True,
        )
    ema_params = jax.tree_util.tree_map(jnp.copy, params)

    n_params, pred_params = (
        count_parameters(params),
        count_parameters(params["predictor"]),
    )
    print(
        f"Model parameters: total={n_params:,} ({n_params / 1e6:.2f}M), "
        f"{model_cfg.predictor_type} predictor={pred_params:,} | "
        f"encoder={model_cfg.encoder_type} ({model_cfg.subsampling_factor}x, {model_cfg.compute_dtype}, "
        f"pos={'RoPE' if model_cfg.use_rope else 'NoPE'}, hat={model_cfg.hat}), "
        f"streaming causal={model_cfg.causal}, left_context={model_cfg.left_context}, right_context={model_cfg.right_context}",
        flush=True,
    )

    updates_per_epoch = max(1, len(train_loader) // args.grad_accum)
    if args.max_updates is not None:
        total_updates = int(args.max_updates)
        max_epochs = max(
            1, (total_updates + updates_per_epoch - 1) // updates_per_epoch
        )
    else:
        total_updates = args.epochs * updates_per_epoch
        max_epochs = args.epochs

    optim_cfg = OptimConfig(
        optimizer=args.optimizer,
        lr_schedule=args.lr_schedule,
        lr=args.lr,
        end_lr=args.end_lr,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        decay_steps=args.decay_steps,
        decay_ratio=args.decay_ratio,
        wsd_decay=args.wsd_decay,
        weight_decay=args.weight_decay,
        wd_mask_2d=args.wd_mask_2d,
        grad_clip=args.grad_clip,
        b1=args.b1,
        b2=args.b2,
        eps=args.eps,
        momentum=args.momentum,
        nesterov=args.nesterov,
        muon_beta=args.muon_beta,
        muon_consistent_rms=args.muon_consistent_rms,
        adam_lr_ratio=args.adam_lr_ratio,
    )
    optimizer, schedule = build_optimizer(optim_cfg, total_updates)
    wu_steps, dec_steps = resolve_schedule_steps(optim_cfg, total_updates)
    print(
        f"Optimizer: {optim_cfg.optimizer} (lr={optim_cfg.lr:.2e}, wd={optim_cfg.weight_decay}, "
        f"wd_mask_2d={optim_cfg.wd_mask_2d}, clip={optim_cfg.grad_clip}, b1={optim_cfg.b1}, "
        f"b2={optim_cfg.b2}, mom={optim_cfg.momentum}) | "
        f"Schedule: {optim_cfg.lr_schedule} (warmup={wu_steps}, decay={dec_steps}, total={total_updates} steps)",
        flush=True,
    )
    opt_state = optimizer.init(params)

    best_dev_wer, global_update, start_epoch = float("inf"), 0, 1
    state_path = save_dir / "train_state.msgpack"
    if args.resume and state_path.exists():
        params, ema_params, opt_state, rng, state_meta = load_train_state(
            state_path, params, ema_params, opt_state, rng
        )
        start_epoch = int(state_meta["epoch"]) + 1
        global_update = int(state_meta["global_update"])
        best_dev_wer = float(state_meta["best_metric"])
        train_loader._epoch = start_epoch - 1
        print(
            f"Resumed {state_path} | start_epoch={start_epoch}/{args.epochs}, "
            f"global_update={global_update}, best_dev_wer={best_dev_wer:.2f}%",
            flush=True,
        )

    init_accum, accum_loss_and_grads, apply_accum_grads, single_train_step = (
        build_grad_and_update_fns(
            model,
            optimizer,
            feature_augment,
            args.sigma,
            args.fastemit_lambda,
            args.ema_decay,
            args.grad_accum,
            freeze_encoder_steps=args.freeze_encoder_steps,
            encoder_lr_scale=args.encoder_lr_scale,
        )
    )
    dev_feats, dev_refs, dev_sec = _extract_eval_feats(
        dev_records, extractor, args.eval_max_utts
    )
    extra_dev = (
        _extract_eval_feats(extra_dev_records, extractor, args.eval_max_utts)
        if extra_dev_records is not None
        else None
    )
    history_path = save_dir / "history.jsonl"
    tb_logger = TensorBoardLogger(save_dir / "tb" if args.tensorboard else None)

    def _evaluate_and_maybe_save(
        epoch: int, step: int
    ) -> tuple[dict[str, Any], dict[str, float], str]:
        nonlocal best_dev_wer
        dev_res, dev_hyps = _eval_split(
            model,
            ema_params,
            tokenizer,
            dev_feats,
            dev_refs,
            dev_sec,
            mode="greedy",
        )
        dev_cer, dev_wer = float(dev_res["cer_pct"]), float(dev_res["wer_pct"])
        fps = float(dev_res["frames_per_step"])

        extra_metrics: dict[str, float] = {}
        extra_str = ""
        if extra_dev is not None and args.extra_dev_split:
            e_feats, e_refs, e_sec = extra_dev
            e_res, _ = _eval_split(
                model,
                ema_params,
                tokenizer,
                e_feats,
                e_refs,
                e_sec,
                mode="greedy",
            )
            tp = args.extra_dev_split.replace("-", "_")
            extra_metrics = {
                f"{tp}_cer": float(e_res["cer_pct"]),
                f"{tp}_wer": float(e_res["wer_pct"]),
                f"{tp}_fps": float(e_res["frames_per_step"]),
            }
            tb_logger.add_scalar(
                f"eval/{tp}_cer_pct", extra_metrics[f"{tp}_cer"], step
            )
            tb_logger.add_scalar(
                f"eval/{tp}_wer_pct", extra_metrics[f"{tp}_wer"], step
            )
            tb_logger.add_scalar(
                f"eval/{tp}_frames_per_step", extra_metrics[f"{tp}_fps"], step
            )
            extra_str = (
                f" | {args.extra_dev_split}_CER={extra_metrics[f'{tp}_cer']:5.2f}%"
                f" WER={extra_metrics[f'{tp}_wer']:5.2f}%"
            )

        samples = [
            f"- **REF:** `{dev_refs[i]}`  \n  **HYP:** `{dev_hyps[i]}`"
            for i in range(min(5, len(dev_refs)))
        ]
        tb_logger.add_text("eval/dev_samples", "\n\n".join(samples), step)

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
                    "global_update": step,
                    "dev_greedy_cer": dev_cer,
                    "dev_greedy_wer": dev_wer,
                    "frames_per_step": fps,
                    **extra_metrics,
                },
                spm_model_path=spm_model_path,
            )
            improved = " *BEST*"
        return dev_res, extra_metrics, f"{extra_str}{improved}"

    def _flush_pending(
        pending_l: list[Array],
        pending_g: list[Array],
        upd_l: list[float],
        upd_g: list[float],
    ) -> tuple[float, float]:
        if not pending_l:
            return (upd_l[-1] if upd_l else 0.0, upd_g[-1] if upd_g else 0.0)
        vals_l = [float(x) for x in jax.device_get(pending_l)]
        vals_g = [float(x) for x in jax.device_get(pending_g)]
        upd_l.extend(vals_l)
        upd_g.extend(vals_g)
        pending_l.clear()
        pending_g.clear()
        return vals_l[-1], vals_g[-1]

    for epoch in range(start_epoch, max_epochs + 1):
        ep_t0 = time.time()
        update_losses: list[float] = []
        gnorms: list[float] = []
        pending_losses: list[Array] = []
        pending_gnorms: list[Array] = []
        accum_loss, accum_grads = init_accum(params)
        accum_count = 0

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            mean_u_loss: Array | None = None
            gnorm: Array | None = None
            b_args = (
                jnp.asarray(batch.feats),
                jnp.asarray(batch.feat_lengths),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.target_lengths),
            )
            if args.grad_accum == 1:
                params, ema_params, opt_state, mean_u_loss, gnorm = (
                    single_train_step(
                        params,
                        ema_params,
                        opt_state,
                        *b_args,
                        step_rng,
                        jnp.int32(global_update),
                    )
                )
            else:
                accum_loss, accum_grads = accum_loss_and_grads(
                    accum_loss, accum_grads, params, *b_args, step_rng
                )
                accum_count += 1
                if accum_count == args.grad_accum:
                    params, ema_params, opt_state, mean_u_loss, gnorm = (
                        apply_accum_grads(
                            params,
                            ema_params,
                            opt_state,
                            accum_loss,
                            accum_grads,
                            jnp.int32(global_update),
                        )
                    )
                    accum_loss, accum_grads = init_accum(params)
                    accum_count = 0

            if mean_u_loss is None or gnorm is None:
                continue
            pending_losses.append(mean_u_loss)
            pending_gnorms.append(gnorm)
            global_update += 1

            need_tb = tb_logger.enabled and (
                global_update % args.tb_log_every == 0
            )
            need_log = global_update % 200 == 0
            reached_max = (
                args.max_updates is not None and global_update >= total_updates
            )
            need_eval = args.eval_every_updates > 0 and (
                global_update % args.eval_every_updates == 0
            )
            if not (need_tb or need_log or need_eval or reached_max):
                continue

            loss_val, gnorm_val = _flush_pending(
                pending_losses, pending_gnorms, update_losses, gnorms
            )
            cur_lr_mid = float(np.asarray(schedule(global_update)))
            if need_tb:
                tb_logger.log_train_step(
                    step=global_update,
                    loss=loss_val,
                    grad_norm=gnorm_val,
                    lr=cur_lr_mid,
                )
                tb_logger.flush()
            if need_log or reached_max:
                recent = float(np.mean(update_losses[-200:]))
                print(
                    f"  [Epoch {epoch:3d} | upd {global_update:5d}/{total_updates} | {time.time() - ep_t0:5.1f}s] "
                    f"lr={cur_lr_mid:.2e} | loss={recent:6.2f} | gnorm={gnorm_val:5.2f}",
                    flush=True,
                )
            if need_eval:
                dev_res, extra_metrics, suffix = _evaluate_and_maybe_save(
                    epoch, global_update
                )
                recent = float(np.mean(update_losses[-200:]))
                tb_logger.add_scalar(
                    "eval/dev_cer_pct", dev_res["cer_pct"], global_update
                )
                tb_logger.add_scalar(
                    "eval/dev_wer_pct", dev_res["wer_pct"], global_update
                )
                tb_logger.add_scalar(
                    "eval/frames_per_step",
                    dev_res["frames_per_step"],
                    global_update,
                )
                for dk, frac in dev_res["duration_distribution"].items():
                    tb_logger.add_scalar(
                        f"eval/dur_{dk}_pct", frac * 100.0, global_update
                    )
                tb_logger.flush()
                print(
                    f"  [EVAL Epoch {epoch:3d} | upd {global_update:5d}/{total_updates}] "
                    f"lr={cur_lr_mid:.2e} | loss={recent:6.2f} | "
                    f"dev_CER={dev_res['cer_pct']:5.2f}% | dev_WER={dev_res['wer_pct']:5.2f}% | "
                    f"fps={dev_res['frames_per_step']:.2f}{suffix}",
                    flush=True,
                )
                append_jsonl(
                    history_path,
                    {
                        "epoch": epoch,
                        "global_update": global_update,
                        "mid_epoch": True,
                        "lr": cur_lr_mid,
                        "train_loss": recent,
                        "dev_greedy_cer": dev_res["cer_pct"],
                        "dev_greedy_wer": dev_res["wer_pct"],
                        "frames_per_step": dev_res["frames_per_step"],
                        "duration_distribution": dev_res[
                            "duration_distribution"
                        ],
                        **extra_metrics,
                    },
                )
            if reached_max:
                break

        _flush_pending(pending_losses, pending_gnorms, update_losses, gnorms)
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

        hit_max_updates = (
            args.max_updates is not None and global_update >= total_updates
        )
        if (
            (epoch % args.eval_every == 0)
            or (epoch in (1, max_epochs))
            or hit_max_updates
        ):
            dev_res, extra_metrics, suffix = _evaluate_and_maybe_save(
                epoch, global_update
            )
            dur_dist = dev_res["duration_distribution"]
            hist_entry.update(
                {
                    "dev_greedy_cer": dev_res["cer_pct"],
                    "dev_greedy_wer": dev_res["wer_pct"],
                    "frames_per_step": dev_res["frames_per_step"],
                    "duration_distribution": dur_dist,
                    **extra_metrics,
                }
            )
            tb_logger.log_epoch(
                step=global_update,
                epoch=epoch,
                epoch_sec=ep_sec,
                train_loss=mean_loss,
                grad_norm=mean_gnorm,
                lr=cur_lr,
                dev_cer_pct=dev_res["cer_pct"],
                dev_wer_pct=dev_res["wer_pct"],
                frames_per_step=dev_res["frames_per_step"],
                duration_distribution=dur_dist,
            )
            tb_logger.flush()
            dur_str = ", ".join(
                f"d={d}:{dur_dist[str(d)] * 100:.0f}%" for d in model.durations
            )
            print(
                f"Epoch {epoch:3d}/{max_epochs} ({ep_sec:5.1f}s) | lr={cur_lr:.2e} | "
                f"train_loss={mean_loss:6.2f} | gnorm={mean_gnorm:5.2f} | "
                f"dev_CER={dev_res['cer_pct']:5.2f}% | dev_WER={dev_res['wer_pct']:5.2f}% | "
                f"frames/step={dev_res['frames_per_step']:.2f} [{dur_str}]{suffix}",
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
                f"Epoch {epoch:3d}/{max_epochs} ({ep_sec:5.1f}s) | lr={cur_lr:.2e} | "
                f"train_loss={mean_loss:6.2f} | gnorm={mean_gnorm:5.2f}",
                flush=True,
            )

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
        append_jsonl(history_path, hist_entry)
        if hit_max_updates:
            break

    # Final evaluation on test split
    best_path = (
        save_dir / "best.msgpack"
        if (save_dir / "best.msgpack").exists()
        else save_dir / "last.msgpack"
    )
    with open(best_path, "rb") as f:
        best_params = serialization.from_bytes(params, f.read())

    test_feats, test_refs, test_audio_sec = _extract_eval_feats(
        test_records, extractor, args.test_max_utts
    )
    g_res, _ = _eval_split(
        model,
        best_params,
        tokenizer,
        test_feats,
        test_refs,
        test_audio_sec,
        mode="greedy",
    )
    print(
        f"\n[LibriSpeech {args.test_split} ({len(test_refs)} utts) - TDT Greedy "
        f"({g_res['decode_sec']:.1f}s, RTF={g_res['rtf']:.4f})] "
        f"CER={g_res['cer_pct']:.2f}% | WER={g_res['wer_pct']:.2f}% | frames/step={g_res['frames_per_step']:.2f}",
        flush=True,
    )
    dur_summary = ", ".join(
        f"d={d}: {g_res['duration_distribution'][str(d)] * 100:.1f}%"
        for d in model.durations
    )
    print(f"  Duration distribution (greedy): {dur_summary}", flush=True)

    b_res, _ = _eval_split(
        model,
        best_params,
        tokenizer,
        test_feats,
        test_refs,
        test_audio_sec,
        mode="beam",
        beam_size=args.beam_size,
    )
    print(
        f"[LibriSpeech {args.test_split} ({len(test_refs)} utts) - TDT Beam "
        f"(beam_size={args.beam_size}, {b_res['decode_sec']:.1f}s, RTF={b_res['rtf']:.4f})] "
        f"CER={b_res['cer_pct']:.2f}% | WER={b_res['wer_pct']:.2f}%",
        flush=True,
    )

    eval_summary = {
        "checkpoint": str(best_path),
        "test_split": args.test_split,
        "num_utts": len(test_refs),
        "audio_sec": test_audio_sec,
        "greedy": g_res,
        "beam": b_res,
    }
    with open(save_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    tb_logger.log_split_eval(
        step=global_update, split=args.test_split, greedy=g_res, beam=b_res
    )
    tb_logger.close()


if __name__ == "__main__":
    main()
