"""Self-supervised BEST-RQ pretraining for SpeechEncoder on LibriSpeech (960h)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any, cast

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import flax.serialization as serialization
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree, jaxtyped
import numpy as np
import optax
from typeguard import typechecked

from jax_tdt.bestrq import (
    BestRQConfig,
    BestRQModel,
    RandomProjectionQuantizer,
    apply_bestrq_mask,
    bestrq_loss,
)
from jax_tdt.checkpoint import load_train_state, save_train_state
from jax_tdt.encoder import build_conformer_encoder, build_transformer_encoder
from jax_tdt.features import FeatureConfig, LogMelFeatureExtractor
from jax_tdt.librispeech import GrainLibriSpeechDataLoader
from jax_tdt.model import TDTConfig
from jax_tdt.optim import OptimConfig, build_optimizer, resolve_schedule_steps
from jax_tdt.tensorboard import TensorBoardLogger
from jax_tdt.train_utils import (
    append_jsonl,
    configure_jax,
    count_parameters,
    load_librispeech_splits,
    update_ema,
)


class _NoOpTokenizer:
    """Zero-cost dummy tokenizer for unlabeled self-supervised BEST-RQ pretraining."""

    vocab_size: int = 2
    blank_id: int = 0

    def encode(self, text: str) -> list[int]:
        del text
        return [1]

    def decode(self, ids: Any) -> str:
        del ids
        return ""


def _save_pretrained_encoder(
    path: Path,
    encoder_params: PyTree,
    model_cfg: TDTConfig,
    feature_cfg: FeatureConfig,
    bestrq_cfg: BestRQConfig,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = path.with_name(path.name + ".tmp")
    with open(tmp_bin, "wb") as f:
        f.write(serialization.to_bytes(encoder_params))
    os.replace(tmp_bin, path)

    meta_path = path.with_suffix(".json")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    payload = {
        "model_config": asdict(model_cfg),
        "feature_config": asdict(feature_cfg),
        "bestrq_config": asdict(bestrq_cfg),
        "metadata": metadata,
    }
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_meta, meta_path)


def _build_step_fns(
    model: BestRQModel,
    rpq: RandomProjectionQuantizer,
    optimizer: optax.GradientTransformation,
    bestrq_cfg: BestRQConfig,
    ema_decay: float,
    grad_accum: int,
    causal: bool = False,
):
    def _batch_metrics_and_grads(
        params: PyTree,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> tuple[
        tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]], PyTree
    ]:
        mask_rng, drop_rng = jax.random.split(rng)
        targets = rpq.quantize(
            feats, stride=bestrq_cfg.subsampling_factor, causal=causal
        )
        masked_feats, masked_sub = apply_bestrq_mask(
            feats,
            feat_lengths,
            mask_rng,
            mask_prob=bestrq_cfg.mask_prob,
            mask_length=bestrq_cfg.mask_length,
            noise_std=bestrq_cfg.noise_std,
            stride=bestrq_cfg.subsampling_factor,
            causal=causal,
        )

        def loss_fn(
            p: PyTree,
        ) -> tuple[Float[Array, ""], tuple[Float[Array, ""], Float[Array, ""]]]:
            logits, _ = cast(
                tuple[Array, Array],
                model.apply(
                    {"params": p},
                    masked_feats,
                    feat_lengths,
                    deterministic=False,
                    rngs={"dropout": drop_rng},
                ),
            )
            loss, acc, mfrac = bestrq_loss(logits, targets, masked_sub)
            return loss, (acc, mfrac)

        (loss, (acc, mfrac)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params
        )
        return (loss, acc, mfrac), grads

    def _apply_step(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        grads: PyTree,
        metrics: tuple[Array, Array, Array],
        step: Int[Array, ""],
    ) -> tuple[
        PyTree,
        PyTree,
        optax.OptState,
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
    ]:
        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        new_ema = update_ema(ema_params, new_params, step, ema_decay)
        return (
            new_params,
            new_ema,
            new_opt_state,
            metrics[0],
            metrics[1],
            metrics[2],
            grad_norm,
        )

    @jax.jit
    def init_accum(
        params: PyTree,
    ) -> tuple[
        tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]], PyTree
    ]:
        z = jnp.float32(0.0)
        return (z, z, z), jax.tree_util.tree_map(jnp.zeros_like, params)

    @jax.jit
    @jaxtyped(typechecker=typechecked)
    def accum_step(
        accum_metrics: tuple[
            Float[Array, ""], Float[Array, ""], Float[Array, ""]
        ],
        accum_grads: PyTree,
        params: PyTree,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> tuple[
        tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]], PyTree
    ]:
        (loss, acc, mfrac), grads = _batch_metrics_and_grads(
            params, feats, feat_lengths, rng
        )
        next_m = (
            accum_metrics[0] + loss,
            accum_metrics[1] + acc,
            accum_metrics[2] + mfrac,
        )
        return next_m, jax.tree_util.tree_map(jnp.add, accum_grads, grads)

    @jax.jit
    def apply_accum(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        accum_metrics: tuple[
            Float[Array, ""], Float[Array, ""], Float[Array, ""]
        ],
        accum_grads: PyTree,
        step: Int[Array, ""],
    ) -> tuple[
        PyTree,
        PyTree,
        optax.OptState,
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
    ]:
        inv = jnp.float32(1.0 / float(grad_accum))
        mean_m = (
            accum_metrics[0] * inv,
            accum_metrics[1] * inv,
            accum_metrics[2] * inv,
        )
        mean_g = jax.tree_util.tree_map(lambda g: g * inv, accum_grads)
        return _apply_step(params, ema_params, opt_state, mean_g, mean_m, step)

    @jax.jit
    @jaxtyped(typechecker=typechecked)
    def single_step(
        params: PyTree,
        ema_params: PyTree,
        opt_state: optax.OptState,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
        step: Int[Array, ""],
    ) -> tuple[
        PyTree,
        PyTree,
        optax.OptState,
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
        Float[Array, ""],
    ]:
        metrics, grads = _batch_metrics_and_grads(
            params, feats, feat_lengths, rng
        )
        return _apply_step(params, ema_params, opt_state, grads, metrics, step)

    return init_accum, accum_step, apply_accum, single_step


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Self-supervised BEST-RQ pretraining on LibriSpeech"
    )
    p.add_argument("--data-dir", type=str, default="data/librispeech")
    p.add_argument("--save-dir", type=str, default="checkpoints/bestrq_ls960")
    p.add_argument(
        "--train-splits",
        type=str,
        nargs="+",
        default=["train-clean-100", "train-clean-360", "train-other-500"],
    )
    p.add_argument("--max-duration-sec", type=float, default=16.7)
    p.add_argument("--max-updates", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument(
        "--bucket-sort", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--worker-count", type=int, default=0)
    p.add_argument("--read-threads", type=int, default=8)
    # Encoder architecture
    p.add_argument(
        "--encoder-type",
        type=str,
        default="conformer",
        choices=["transformer", "conformer"],
    )
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--conv-channels", type=int, default=48)
    p.add_argument("--conv-kernel-size", type=int, default=9)
    p.add_argument("--subsampling-factor", type=int, default=8, choices=[4, 8])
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
        "--causal", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--left-context", type=int, default=32)
    p.add_argument("--right-context", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--compute-dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16"],
    )
    # BEST-RQ quantizer & masking
    p.add_argument("--num-codebooks", type=int, default=4)
    p.add_argument("--codebook-size", type=int, default=4096)
    p.add_argument("--codebook-dim", type=int, default=16)
    p.add_argument("--mask-prob", type=float, default=0.015)
    p.add_argument("--mask-length", type=int, default=40)
    p.add_argument("--noise-std", type=float, default=0.1)
    # Optimizer & step-based schedule
    p.add_argument(
        "--optimizer",
        type=str,
        default="muon",
        choices=["adamw", "rmspropw", "muon", "ademamix", "lion"],
    )
    p.add_argument(
        "--lr-schedule",
        type=str,
        default="wsd",
        choices=["cosine", "wsd", "inv_sqrt"],
    )
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--end-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument(
        "--wd-mask-2d", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--decay-steps", type=int, default=5000)
    p.add_argument(
        "--wsd-decay",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "sqrt"],
    )
    p.add_argument("--b1", type=float, default=0.9)
    p.add_argument("--b2", type=float, default=0.98)
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--muon-beta", type=float, default=0.95)
    p.add_argument("--muon-consistent-rms", type=float, default=0.2)
    p.add_argument("--adam-lr-ratio", type=float, default=0.67)
    p.add_argument("--ema-decay", type=float, default=0.999)
    # Logging & checkpointing
    p.add_argument("--save-every-updates", type=int, default=5000)
    p.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--xla-cache-dir", type=str, default=".cache/jax_xla")
    p.add_argument(
        "--tensorboard", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--tb-log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_jax(args.xla_cache_dir)
    print(f"JAX devices: {jax.devices()}", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_librispeech_splits(
        args.train_splits, args.data_dir, max_duration_sec=args.max_duration_sec
    )
    print(
        f"BEST-RQ data loaded | utts={len(train_records)} ({sum(r.duration_sec for r in train_records) / 3600.0:.1f}h)",
        flush=True,
    )

    feature_cfg = FeatureConfig()
    extractor = LogMelFeatureExtractor(feature_cfg)
    # Self-supervised BEST-RQ does not use text labels; skip tokenization overhead completely
    dummy_tok = _NoOpTokenizer()
    train_loader = GrainLibriSpeechDataLoader(
        train_records,
        tokenizer=dummy_tok,
        feature_extractor=extractor,
        batch_size=args.batch_size,
        shuffle=True,
        bucket_sort=args.bucket_sort,
        drop_last=True,
        speed_factors=(0.9, 1.0, 1.1),
        seed=args.seed,
        time_buckets=(768, 1280, 1600, 1920),
        target_buckets=(4,),
        worker_count=args.worker_count,
        read_threads=args.read_threads,
    )

    dtype = jnp.bfloat16 if args.compute_dtype == "bfloat16" else jnp.float32
    model_cfg = TDTConfig(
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
        compute_dtype=args.compute_dtype,
    )
    enc_kwargs: dict[str, Any] = dict(
        d_model=model_cfg.d_model,
        num_heads=model_cfg.num_heads,
        num_layers=model_cfg.num_layers,
        d_ff=model_cfg.d_ff,
        conv_channels=model_cfg.conv_channels,
        dropout_rate=model_cfg.encoder_dropout,
        causal=model_cfg.causal,
        left_context=model_cfg.left_context,
        right_context=model_cfg.right_context,
        subsampling_factor=model_cfg.subsampling_factor,
        use_rope=model_cfg.use_rope,
        scan_layers=model_cfg.scan_layers,
        remat=model_cfg.remat,
        dtype=dtype,
    )
    encoder = (
        build_conformer_encoder(
            **enc_kwargs, conv_kernel_size=model_cfg.conv_kernel_size
        )
        if model_cfg.encoder_type == "conformer"
        else build_transformer_encoder(**enc_kwargs)
    )
    bestrq_cfg = BestRQConfig(
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
        codebook_dim=args.codebook_dim,
        mask_prob=args.mask_prob,
        mask_length=args.mask_length,
        noise_std=args.noise_std,
        subsampling_factor=args.subsampling_factor,
        input_feat_dim=extractor.feature_dim,
    )
    model = BestRQModel(
        encoder=encoder,
        num_codebooks=bestrq_cfg.num_codebooks,
        codebook_size=bestrq_cfg.codebook_size,
        dtype=dtype,
    )

    rng = jax.random.PRNGKey(args.seed)
    rng, rpq_rng, init_rng = jax.random.split(rng, 3)
    rpq = RandomProjectionQuantizer.create(
        rpq_rng,
        input_dim=bestrq_cfg.subsampling_factor * bestrq_cfg.input_feat_dim,
        codebook_dim=bestrq_cfg.codebook_dim,
        codebook_size=bestrq_cfg.codebook_size,
        num_codebooks=bestrq_cfg.num_codebooks,
    )
    params = model.init(
        init_rng,
        jnp.zeros((2, 64, extractor.feature_dim), dtype=jnp.float32),
        jnp.array([64, 48], dtype=jnp.int32),
        deterministic=True,
    )["params"]
    ema_params = jax.tree_util.tree_map(jnp.copy, params)

    n_enc = count_parameters(params["encoder"])
    n_tot = count_parameters(params)
    print(
        f"BEST-RQ model | encoder={n_enc:,} ({n_enc / 1e6:.2f}M), total={n_tot:,} | "
        f"codebooks={bestrq_cfg.num_codebooks}x{bestrq_cfg.codebook_size} (dim={bestrq_cfg.codebook_dim}), "
        f"mask_prob={bestrq_cfg.mask_prob}, mask_len={bestrq_cfg.mask_length} ({bestrq_cfg.mask_length * 10}ms) | "
        f"causal={model_cfg.causal}, left_context={model_cfg.left_context}",
        flush=True,
    )

    total_updates = int(args.max_updates)
    optim_cfg = OptimConfig(
        optimizer=args.optimizer,
        lr_schedule=args.lr_schedule,
        lr=args.lr,
        end_lr=args.end_lr,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        wsd_decay=args.wsd_decay,
        weight_decay=args.weight_decay,
        wd_mask_2d=args.wd_mask_2d,
        grad_clip=args.grad_clip,
        b1=args.b1,
        b2=args.b2,
        momentum=args.momentum,
        muon_beta=args.muon_beta,
        muon_consistent_rms=args.muon_consistent_rms,
        adam_lr_ratio=args.adam_lr_ratio,
    )
    optimizer, schedule = build_optimizer(optim_cfg, total_updates)
    wu_steps, dec_steps = resolve_schedule_steps(optim_cfg, total_updates)
    print(
        f"Optimizer: {optim_cfg.optimizer} (lr={optim_cfg.lr:.2e}, wd={optim_cfg.weight_decay}) | "
        f"Schedule: {optim_cfg.lr_schedule} (warmup={wu_steps}, decay={dec_steps}, total={total_updates} steps)",
        flush=True,
    )
    opt_state = optimizer.init(params)

    global_update, start_epoch = 0, 1
    state_path = save_dir / "train_state.msgpack"
    if args.resume and state_path.exists():
        params, ema_params, opt_state, rng, smeta = load_train_state(
            state_path, params, ema_params, opt_state, rng
        )
        start_epoch = int(smeta["epoch"]) + 1
        global_update = int(smeta["global_update"])
        train_loader._epoch = start_epoch - 1
        print(
            f"Resumed {state_path} at global_update={global_update}/{total_updates}",
            flush=True,
        )

    init_accum, accum_step, apply_accum, single_step = _build_step_fns(
        model,
        rpq,
        optimizer,
        bestrq_cfg,
        args.ema_decay,
        args.grad_accum,
        causal=model_cfg.causal,
    )
    tb_logger = TensorBoardLogger(save_dir / "tb" if args.tensorboard else None)
    history_path = save_dir / "history.jsonl"

    t0 = time.time()
    epoch = start_epoch
    while global_update < total_updates:
        pending_l: list[Array] = []
        pending_a: list[Array] = []
        pending_m: list[Array] = []
        pending_g: list[Array] = []
        recent_l: list[float] = []
        recent_a: list[float] = []
        accum_metrics, accum_grads = init_accum(params)
        accum_count = 0

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            f_arr = jnp.asarray(batch.feats)
            l_arr = jnp.asarray(batch.feat_lengths)
            loss_v: Array | None = None
            acc_v: Array | None = None
            mfrac_v: Array | None = None
            gnorm_v: Array | None = None

            if args.grad_accum == 1:
                (
                    params,
                    ema_params,
                    opt_state,
                    loss_v,
                    acc_v,
                    mfrac_v,
                    gnorm_v,
                ) = single_step(
                    params,
                    ema_params,
                    opt_state,
                    f_arr,
                    l_arr,
                    step_rng,
                    jnp.int32(global_update),
                )
            else:
                accum_metrics, accum_grads = accum_step(
                    accum_metrics, accum_grads, params, f_arr, l_arr, step_rng
                )
                accum_count += 1
                if accum_count == args.grad_accum:
                    (
                        params,
                        ema_params,
                        opt_state,
                        loss_v,
                        acc_v,
                        mfrac_v,
                        gnorm_v,
                    ) = apply_accum(
                        params,
                        ema_params,
                        opt_state,
                        accum_metrics,
                        accum_grads,
                        jnp.int32(global_update),
                    )
                    accum_metrics, accum_grads = init_accum(params)
                    accum_count = 0

            if (
                loss_v is None
                or acc_v is None
                or mfrac_v is None
                or gnorm_v is None
            ):
                continue
            pending_l.append(loss_v)
            pending_a.append(acc_v)
            pending_m.append(mfrac_v)
            pending_g.append(gnorm_v)
            global_update += 1

            need_tb = tb_logger.enabled and (
                global_update % args.tb_log_every == 0
            )
            need_log = global_update % 200 == 0
            need_save = (
                args.save_every_updates > 0
                and global_update % args.save_every_updates == 0
            ) or (global_update >= total_updates)
            if not (need_tb or need_log or need_save):
                continue

            vl, va, vm, vg = jax.device_get(
                (pending_l, pending_a, pending_m, pending_g)
            )
            pending_l.clear()
            pending_a.clear()
            pending_m.clear()
            pending_g.clear()
            recent_l.extend(float(x) for x in vl)
            recent_a.extend(float(x) for x in va)
            cur_lr = float(np.asarray(schedule(global_update)))
            last_l, last_a, last_m, last_g = (
                float(vl[-1]),
                float(va[-1]),
                float(vm[-1]),
                float(vg[-1]),
            )

            if need_tb:
                tb_logger.add_scalar("pretrain/loss", last_l, global_update)
                tb_logger.add_scalar(
                    "pretrain/acc_pct", last_a * 100.0, global_update
                )
                tb_logger.add_scalar(
                    "pretrain/mask_frac", last_m, global_update
                )
                tb_logger.add_scalar(
                    "pretrain/grad_norm", last_g, global_update
                )
                tb_logger.add_scalar("pretrain/lr", cur_lr, global_update)
                tb_logger.flush()
            if need_log or global_update >= total_updates:
                mean_l = float(np.mean(recent_l[-200:]))
                mean_a = float(np.mean(recent_a[-200:])) * 100.0
                elapsed = time.time() - t0
                print(
                    f"  [BEST-RQ ep {epoch:2d} | upd {global_update:5d}/{total_updates} | {elapsed:6.1f}s] "
                    f"lr={cur_lr:.2e} | loss={mean_l:6.3f} | acc={mean_a:5.2f}% | "
                    f"mask={last_m * 100:4.1f}% | gnorm={last_g:5.2f}",
                    flush=True,
                )
            if need_save:
                mean_l = float(np.mean(recent_l[-200:]))
                mean_a = float(np.mean(recent_a[-200:])) * 100.0
                meta = {
                    "epoch": epoch,
                    "global_update": global_update,
                    "pretrain_loss": mean_l,
                    "pretrain_acc_pct": mean_a,
                    "lr": cur_lr,
                }
                _save_pretrained_encoder(
                    save_dir / "encoder.msgpack",
                    ema_params["encoder"],
                    model_cfg,
                    feature_cfg,
                    bestrq_cfg,
                    meta,
                )
                save_train_state(
                    state_path,
                    params=params,
                    ema_params=ema_params,
                    opt_state=opt_state,
                    rng=rng,
                    epoch=epoch,
                    global_update=global_update,
                    best_metric=mean_l,
                )
                append_jsonl(history_path, meta)
                print(
                    f"  Saved pretrained encoder -> {save_dir / 'encoder.msgpack'}",
                    flush=True,
                )
            if global_update >= total_updates:
                break
        epoch += 1

    tb_logger.close()
    print(
        f"BEST-RQ pretraining complete in {(time.time() - t0) / 60.0:.1f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
