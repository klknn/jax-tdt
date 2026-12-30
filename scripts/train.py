"""Train a tiny Transformer + Stateless Predictor TDT model on CMU AN4."""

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

from jax_tdt.data import CharTokenizer, GrainDataLoader, load_an4_datasets
from jax_tdt.decoding import decode_dataset
from jax_tdt.features import (
    FeatureConfig,
    LogMelFeatureExtractor,
    SpecAugment,
    SpeedPerturbAugment,
)
from jax_tdt.loss import tdt_loss
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.model import TDTConfig, TDTModel, build_tdt_model
from jax_tdt.protocols import FeatureAugmentProtocol
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree, jaxtyped
from typeguard import typechecked


def count_parameters(params: PyTree) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def save_checkpoint(
    path: Path,
    params: PyTree,
    model_config: TDTConfig,
    feature_config: FeatureConfig,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(serialization.to_bytes(params))
    meta_path = path.with_suffix(".json")
    payload = {
        "model_config": dataclasses.asdict(model_config),
        "feature_config": dataclasses.asdict(feature_config),
        "metadata": metadata,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_train_and_eval_steps(
    model: TDTModel,
    optimizer: optax.GradientTransformation,
    feature_augment: FeatureAugmentProtocol,
    sigma: float,
    fastemit_lambda: float,
    ema_decay: float,
):
    @jax.jit
    @jaxtyped(typechecker=typechecked)
    def train_step(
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
            per_ex_loss = tdt_loss(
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
            return jnp.mean(per_ex_loss)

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

    @jax.jit
    @jaxtyped(typechecker=typechecked)
    def eval_loss_step(
        params: PyTree,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        targets: Int[Array, "batch target"],
        target_lengths: Int[Array, "batch"],
    ) -> Float[Array, ""]:
        tok_logits, dur_logits, enc_lengths = cast(
            tuple[Array, Array, Array],
            model.apply(
                {"params": params},
                feats,
                feat_lengths,
                targets,
                deterministic=True,
            ),
        )
        per_ex_loss = tdt_loss(
            tok_logits,
            dur_logits,
            targets,
            enc_lengths,
            target_lengths,
            durations=model.durations,
            blank_id=model.blank_id,
            sigma=0.0,
            fastemit_lambda=0.0,
            hat=model.hat,
        )
        return jnp.mean(per_ex_loss)

    return train_step, eval_loss_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny TDT ASR model on AN4")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--fastemit-lambda", type=float, default=0.0)
    parser.add_argument("--durations", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=768)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--causal", action="store_true", default=False)
    parser.add_argument("--left-context", type=int, default=None)
    parser.add_argument("--right-context", type=int, default=None)
    parser.add_argument("--pred-embed-dim", type=int, default=64)
    parser.add_argument("--pred-context-size", type=int, default=2)
    parser.add_argument("--joint-dim", type=int, default=256)
    parser.add_argument("--hat", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--freq-mask", type=int, default=15)
    parser.add_argument("--time-mask", type=int, default=30)
    parser.add_argument("--val-speakers", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"JAX devices: {jax.devices()}", flush=True)

    feature_cfg = FeatureConfig()
    tokenizer = CharTokenizer()
    feature_extractor = LogMelFeatureExtractor(feature_cfg)
    waveform_augment = SpeedPerturbAugment(factors=(0.9, 1.0, 1.1))
    feature_augment = SpecAugment(
        freq_mask_param=args.freq_mask,
        num_freq_masks=2,
        time_mask_param=args.time_mask,
        num_time_masks=2,
        max_time_mask_ratio=0.15,
    )

    t0 = time.time()
    train_utts, val_utts, test_utts, tokenizer = load_an4_datasets(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        waveform_augment=waveform_augment,
        val_speakers=args.val_speakers,
        seed=args.seed,
    )
    print(
        f"Loaded AN4 in {time.time() - t0:.1f}s | "
        f"train={len(train_utts)} (3x speed-perturbed), val={len(val_utts)}, test={len(test_utts)}, "
        f"vocab={tokenizer.vocab_size}",
        flush=True,
    )

    train_loader = GrainDataLoader(
        train_utts,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        seed=args.seed,
        pad_token_id=tokenizer.blank_id,
    )
    val_loader = GrainDataLoader(
        val_utts,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        pad_token_id=tokenizer.blank_id,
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
        hat=args.hat,
    )
    model = build_tdt_model(model_cfg)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    dummy_feats = jnp.zeros((2, 64, feature_extractor.feature_dim), dtype=jnp.float32)
    dummy_lens = jnp.array([64, 48], dtype=jnp.int32)
    dummy_targets = jnp.ones((2, 8), dtype=jnp.int32)
    params = model.init(
        init_rng, dummy_feats, dummy_lens, dummy_targets, deterministic=True
    )["params"]
    ema_params = jax.tree_util.tree_map(jnp.copy, params)

    n_params = count_parameters(params)
    pred_params = count_parameters(params["predictor"])
    print(
        f"Model parameters: total={n_params:,} ({n_params / 1e6:.2f}M), "
        f"stateless predictor={pred_params:,}",
        flush=True,
    )

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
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

    train_step, eval_loss_step = build_train_and_eval_steps(
        model=model,
        optimizer=optimizer,
        feature_augment=feature_augment,
        sigma=args.sigma,
        fastemit_lambda=args.fastemit_lambda,
        ema_decay=args.ema_decay,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    val_feats = [u.feats for u in val_utts]
    val_refs = [u.text for u in val_utts]

    best_val_cer = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_losses = []
        grad_norms = []

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            params, ema_params, opt_state, loss, gnorm = train_step(
                params,
                ema_params,
                opt_state,
                jnp.asarray(batch.feats),
                jnp.asarray(batch.feat_lengths),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.target_lengths),
                step_rng,
                jnp.int32(global_step),
            )
            train_losses.append(float(loss))
            grad_norms.append(float(gnorm))
            global_step += 1

        mean_train_loss = float(np.mean(train_losses))
        mean_gnorm = float(np.mean(grad_norms))
        cur_lr = float(np.asarray(schedule(global_step)))
        ep_sec = time.time() - ep_t0

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if should_eval:
            val_losses = []
            for vbatch in val_loader:
                vloss = eval_loss_step(
                    ema_params,
                    jnp.asarray(vbatch.feats),
                    jnp.asarray(vbatch.feat_lengths),
                    jnp.asarray(vbatch.targets),
                    jnp.asarray(vbatch.target_lengths),
                )
                val_losses.append(float(vloss))
            mean_val_loss = float(np.mean(val_losses))

            pred_ids, gstats = decode_dataset(
                model, ema_params, val_feats, mode="greedy", max_symbols_per_step=5
            )
            val_hyps = [tokenizer.decode(ids) for ids in pred_ids]
            val_cer = compute_cer(val_refs, val_hyps).error_rate * 100.0
            val_wer = compute_wer(val_refs, val_hyps).error_rate * 100.0
            fps = gstats.get("frames_per_step", 0.0)

            improved = ""
            if val_cer < best_val_cer:
                best_val_cer = val_cer
                save_checkpoint(
                    save_dir / "best.msgpack",
                    ema_params,
                    model_cfg,
                    feature_cfg,
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss": mean_val_loss,
                        "val_greedy_cer": val_cer,
                        "val_greedy_wer": val_wer,
                    },
                )
                improved = " *BEST*"

            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:4.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_train_loss:6.2f} | "
                f"gnorm={mean_gnorm:5.2f} | val_loss={mean_val_loss:6.2f} | "
                f"val_CER={val_cer:5.2f}% | val_WER={val_wer:5.2f}% | "
                f"frames/step={fps:.2f}{improved}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({ep_sec:4.1f}s) | "
                f"lr={cur_lr:.2e} | train_loss={mean_train_loss:6.2f} | "
                f"gnorm={mean_gnorm:5.2f}",
                flush=True,
            )

    save_checkpoint(
        save_dir / "last_ema.msgpack",
        ema_params,
        model_cfg,
        feature_cfg,
        {"epoch": args.epochs, "global_step": global_step, "best_val_cer": best_val_cer},
    )

    best_path = save_dir / "best.msgpack"
    with open(best_path, "rb") as f:
        best_params = serialization.from_bytes(params, f.read())

    test_feats = [u.feats for u in test_utts]
    test_refs = [u.text for u in test_utts]

    t_g = time.time()
    greedy_ids, greedy_stats = decode_dataset(
        model, best_params, test_feats, mode="greedy", max_symbols_per_step=5
    )
    greedy_hyps = [tokenizer.decode(ids) for ids in greedy_ids]
    greedy_cer = compute_cer(test_refs, greedy_hyps)
    greedy_wer = compute_wer(test_refs, greedy_hyps)
    print(
        f"\n[AN4 Test - TDT Greedy ({time.time() - t_g:.1f}s)] "
        f"CER={greedy_cer.error_rate * 100:.2f}% ({greedy_cer.edits}/{greedy_cer.reference_length}) | "
        f"WER={greedy_wer.error_rate * 100:.2f}% | "
        f"frames/step={greedy_stats.get('frames_per_step', 0.0):.2f}",
        flush=True,
    )

    t_b = time.time()
    beam_ids, _ = decode_dataset(
        model,
        best_params,
        test_feats,
        mode="beam",
        beam_size=args.beam_size,
        max_symbols_per_step=5,
    )
    beam_hyps = [tokenizer.decode(ids) for ids in beam_ids]
    beam_cer = compute_cer(test_refs, beam_hyps)
    beam_wer = compute_wer(test_refs, beam_hyps)
    print(
        f"[AN4 Test - TDT Beam (beam_size={args.beam_size}, {time.time() - t_b:.1f}s)] "
        f"CER={beam_cer.error_rate * 100:.2f}% ({beam_cer.edits}/{beam_cer.reference_length}) | "
        f"WER={beam_wer.error_rate * 100:.2f}%",
        flush=True,
    )

    print("\nSample AN4 Test Predictions (Beam Search):")
    for i in range(min(10, len(test_refs))):
        print(f"  REF: {test_refs[i]}")
        print(f"  HYP: {beam_hyps[i]}")


if __name__ == "__main__":
    main()
