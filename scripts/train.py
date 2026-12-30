"""Unified trainer for Lingvo-style Python experiment configs (TDT & BEST-RQ)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree
import numpy as np
import optax
import soundfile as sf

from jax_tdt.bestrq import (
    BestRQModel,
    RandomProjectionQuantizer,
    apply_bestrq_mask,
    bestrq_loss,
)
from jax_tdt.checkpoint import (
    load_params,
    load_train_state,
    save_params,
    save_train_state,
)
from jax_tdt.config import BestRQExperiment, TDTExperiment, load_config
from jax_tdt.data import (
    CharTokenizer,
    GrainDataLoader,
    load_an4_datasets,
)
from jax_tdt.decoding import decode_dataset
from jax_tdt.export import export_stablehlo
from jax_tdt.features import LogMelFeatureExtractor, SpeedPerturbAugment
from jax_tdt.librispeech import (
    GrainLibriSpeechDataLoader,
    LibriSpeechRecord,
    download_librispeech_split,
    parse_librispeech_split,
)
from jax_tdt.loss import tdt_loss
from jax_tdt.metrics import compute_cer, compute_wer
from jax_tdt.model import TDTModel
from jax_tdt.optim import build_optimizer
from jax_tdt.protocols import Tokenizer
from jax_tdt.tensorboard import TensorBoardLogger
from jax_tdt.tokenizer import SentencePieceTokenizer
from jax_tdt.train_utils import (
    configure_jax,
    count_parameters,
    load_librispeech_splits,
    update_ema,
)


class _NoOpTokenizer:
    """Zero-overhead tokenizer stub for unlabeled BEST-RQ pretraining."""

    blank_id: int = 0

    @property
    def vocab_size(self) -> int:
        return 1

    def encode(self, text: str) -> list[int]:
        del text
        return [0]

    def decode(self, ids: Sequence[int]) -> str:
        del ids
        return ""


def _extract_ls_eval(
    records: list[LibriSpeechRecord],
    extractor: LogMelFeatureExtractor,
    max_utts: int | None,
) -> tuple[list[np.ndarray], list[str], float]:
    subset = records[:max_utts] if max_utts is not None else records
    feats, refs, total_sec = [], [], 0.0
    for rec in subset:
        wav, _ = sf.read(str(rec.audio_path), dtype="float32")
        feats.append(extractor(wav.mean(axis=-1) if wav.ndim > 1 else wav))
        refs.append(rec.text)
        total_sec += rec.duration_sec
    return feats, refs, total_sec


def _eval_split(
    model: TDTModel,
    params: PyTree,
    tokenizer: Tokenizer,
    feats: list[np.ndarray],
    refs: list[str],
    *,
    mode: str = "greedy",
    beam_size: int = 8,
) -> tuple[float, float, float]:
    pred_ids, stats = decode_dataset(
        model,
        params,
        feats,
        mode=mode,
        beam_size=beam_size,
        max_symbols_per_step=5,
    )
    hyps = [tokenizer.decode(ids) for ids in pred_ids]
    cer = compute_cer(refs, hyps).error_rate * 100.0
    wer = compute_wer(refs, hyps).error_rate * 100.0
    return cer, wer, float(stats.get("frames_per_step", 0.0))


def _train_tdt(cfg: TDTExperiment, resume: bool) -> None:
    workdir = Path(cfg.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    extractor = LogMelFeatureExtractor(cfg.feature_config)
    spm_path: Path | None = None

    if cfg.dataset == "an4":
        train_u, val_u, test_u, tokenizer = load_an4_datasets(
            data_dir=cfg.data_dir,
            tokenizer=CharTokenizer(),
            feature_extractor=extractor,
            waveform_augment=SpeedPerturbAugment(cfg.speed_factors),
            val_speakers=cfg.val_speakers,
            seed=cfg.seed,
        )
        train_loader = GrainDataLoader(
            train_u,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            seed=cfg.seed,
            pad_token_id=tokenizer.blank_id,
        )
        dev_feats = [u.feats for u in val_u]
        dev_refs = [u.text for u in val_u]
        extra_dev = None
        test_sets = [
            ("test", [u.feats for u in test_u], [u.text for u in test_u])
        ]
    else:
        train_recs = load_librispeech_splits(
            cfg.train_splits, cfg.data_dir, cfg.max_duration_sec
        )
        dev_recs = parse_librispeech_split(
            download_librispeech_split(cfg.dev_split, cfg.data_dir),
            max_duration_sec=None,
        )
        spm_prefix = workdir / f"spm_{cfg.spm_type}_{cfg.spm_vocab_size}"
        spm_path = spm_prefix.with_suffix(".model")
        tokenizer = (
            SentencePieceTokenizer(spm_path)
            if spm_path.exists()
            else SentencePieceTokenizer.train(
                (r.text for r in train_recs),
                model_prefix=spm_prefix,
                vocab_size=cfg.spm_vocab_size,
                model_type=cfg.spm_type,
            )
        )
        train_loader = GrainLibriSpeechDataLoader(
            train_recs,
            tokenizer=tokenizer,
            feature_extractor=extractor,
            batch_size=cfg.batch_size,
            shuffle=True,
            bucket_sort=cfg.bucket_sort,
            drop_last=True,
            speed_factors=cfg.speed_factors,
            seed=cfg.seed,
            time_buckets=cfg.time_buckets,
            target_buckets=cfg.target_buckets,
            read_threads=cfg.read_threads,
        )
        dev_feats, dev_refs, _ = _extract_ls_eval(
            dev_recs, extractor, cfg.eval_max_utts
        )
        extra_dev = None
        if cfg.extra_dev_split:
            e_recs = parse_librispeech_split(
                download_librispeech_split(cfg.extra_dev_split, cfg.data_dir),
                max_duration_sec=None,
            )
            extra_dev = _extract_ls_eval(e_recs, extractor, cfg.eval_max_utts)
        test_sets = []
        for sp in cfg.test_splits:
            t_recs = parse_librispeech_split(
                download_librispeech_split(sp, cfg.data_dir),
                max_duration_sec=None,
            )
            tf, tr, _ = _extract_ls_eval(t_recs, extractor, cfg.eval_max_utts)
            test_sets.append((sp, tf, tr))

    model = cfg.build_model(tokenizer.vocab_size)
    rng = jax.random.PRNGKey(cfg.seed)
    rng, init_rng = jax.random.split(rng)
    params = model.init(
        init_rng,
        jnp.zeros((2, 64, extractor.feature_dim), jnp.float32),
        jnp.array([64, 48], jnp.int32),
        jnp.ones((2, 8), jnp.int32),
        deterministic=True,
    )["params"]

    if cfg.init_encoder_from and not resume:
        p_dict = dict(cast(dict[str, Any], params))
        p_dict["encoder"] = load_params(
            cfg.init_encoder_from, p_dict["encoder"]
        )
        params = p_dict
        print(f"Loaded pretrained encoder from {cfg.init_encoder_from}")

    ema_params = params
    updates_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total_updates = (
        cfg.max_updates
        if cfg.max_updates is not None
        else max(1, cfg.epochs * updates_per_epoch)
    )
    max_epochs = (
        (total_updates + updates_per_epoch - 1) // updates_per_epoch
        if cfg.max_updates is not None
        else cfg.epochs
    )
    optimizer, schedule = build_optimizer(cfg.optimizer, total_updates)
    opt_state = optimizer.init(params)
    print(
        f"TDT model params={count_parameters(params):,} | "
        f"total_updates={total_updates:,} | opt={cfg.optimizer.optimizer}",
        flush=True,
    )

    start_epoch, global_update, best_wer = 1, 0, float("inf")
    state_path = workdir / "train_state.msgpack"
    if resume and state_path.exists():
        (
            params,
            ema_params,
            opt_state,
            rng,
            last_ep,
            global_update,
            best_wer,
        ) = load_train_state(state_path, params, ema_params, opt_state, rng)
        start_epoch = last_ep + 1
        print(f"Resumed from update={global_update}, best_wer={best_wer:.2f}%")

    def _loss_and_grads(
        p: PyTree,
        feats: Array,
        feat_lens: Array,
        targets: Array,
        tgt_lens: Array,
        step_rng: PRNGKeyArray,
    ) -> tuple[Array, PyTree]:
        aug_rng, drop_rng = jax.random.split(step_rng)
        aug_feats = cfg.feature_augment(feats, feat_lens, aug_rng)

        def _loss(pp: PyTree) -> Float[Array, ""]:
            tok_l, dur_l, enc_l = cast(
                tuple[Array, Array, Array],
                model.apply(
                    {"params": pp},
                    aug_feats,
                    feat_lens,
                    targets,
                    deterministic=False,
                    rngs={"dropout": drop_rng},
                ),
            )
            return jnp.mean(
                tdt_loss(
                    tok_l,
                    dur_l,
                    targets,
                    enc_l,
                    tgt_lens,
                    durations=model.durations,
                    blank_id=model.blank_id,
                    sigma=cfg.sigma,
                    fastemit_lambda=cfg.fastemit_lambda,
                    hat=model.hat,
                )
            )

        return jax.value_and_grad(_loss)(p)

    def _apply(
        p: PyTree,
        ema: PyTree,
        ost: optax.OptState,
        grads: PyTree,
        loss: Array,
        step: Int[Array, ""],
    ) -> tuple[PyTree, PyTree, optax.OptState, Array, Array]:
        if cfg.freeze_encoder_steps > 0:
            frozen = step < jnp.int32(cfg.freeze_encoder_steps)
            grads = dict(cast(dict[str, Any], grads))
            grads["encoder"] = jax.tree_util.tree_map(
                lambda g: jnp.where(frozen, jnp.zeros_like(g), g),
                grads["encoder"],
            )
        gnorm = optax.global_norm(grads)
        updates, new_ost = optimizer.update(grads, ost, p)
        if cfg.freeze_encoder_steps > 0 or cfg.encoder_lr_scale != 1.0:
            scale = (
                jnp.where(
                    step < jnp.int32(cfg.freeze_encoder_steps),
                    jnp.float32(0.0),
                    jnp.float32(cfg.encoder_lr_scale),
                )
                if cfg.freeze_encoder_steps > 0
                else jnp.float32(cfg.encoder_lr_scale)
            )
            updates = dict(cast(dict[str, Any], updates))
            updates["encoder"] = jax.tree_util.tree_map(
                lambda u: u * scale, updates["encoder"]
            )
        new_p = optax.apply_updates(p, updates)
        return (
            new_p,
            update_ema(ema, new_p, step, cfg.ema_decay),
            new_ost,
            loss,
            gnorm,
        )

    @jax.jit
    def init_acc(p: PyTree) -> tuple[Array, PyTree]:
        return jnp.float32(0.0), jax.tree_util.tree_map(jnp.zeros_like, p)

    @jax.jit
    def acc_step(
        al: Array,
        ag: PyTree,
        p: PyTree,
        x: Array,
        xl: Array,
        y: Array,
        yl: Array,
        r: PRNGKeyArray,
    ) -> tuple[Array, PyTree]:
        loss, grads = _loss_and_grads(p, x, xl, y, yl, r)
        return al + loss, jax.tree_util.tree_map(jnp.add, ag, grads)

    @jax.jit
    def apply_acc(
        p: PyTree,
        ema: PyTree,
        ost: optax.OptState,
        al: Array,
        ag: PyTree,
        st: Array,
    ) -> tuple[PyTree, PyTree, optax.OptState, Array, Array]:
        inv = jnp.float32(1.0 / float(cfg.grad_accum))
        return _apply(
            p,
            ema,
            ost,
            jax.tree_util.tree_map(lambda g: g * inv, ag),
            al * inv,
            st,
        )

    @jax.jit
    def single_step(
        p: PyTree,
        ema: PyTree,
        ost: optax.OptState,
        x: Array,
        xl: Array,
        y: Array,
        yl: Array,
        r: PRNGKeyArray,
        st: Array,
    ) -> tuple[PyTree, PyTree, optax.OptState, Array, Array]:
        loss, grads = _loss_and_grads(p, x, xl, y, yl, r)
        return _apply(p, ema, ost, grads, loss, st)

    tb = TensorBoardLogger(workdir / "tb" if cfg.tensorboard else None)

    def _run_eval(epoch: int, step: int) -> None:
        nonlocal best_wer
        cer, wer, fps = _eval_split(
            model, ema_params, tokenizer, dev_feats, dev_refs
        )
        tb.add_scalar("eval/dev_cer_pct", cer, step)
        tb.add_scalar("eval/dev_wer_pct", wer, step)
        tb.add_scalar("eval/frames_per_step", fps, step)
        extra_s = ""
        if extra_dev is not None and cfg.extra_dev_split:
            ecer, ewer, _ = _eval_split(
                model, ema_params, tokenizer, extra_dev[0], extra_dev[1]
            )
            tag = cfg.extra_dev_split.replace("-", "_")
            tb.add_scalar(f"eval/{tag}_cer_pct", ecer, step)
            tb.add_scalar(f"eval/{tag}_wer_pct", ewer, step)
            extra_s = (
                f" | {cfg.extra_dev_split} CER={ecer:5.2f}% WER={ewer:5.2f}%"
            )
        mark = ""
        if wer < best_wer:
            best_wer = wer
            save_params(workdir / "best.msgpack", ema_params)
            mark = " *BEST*"
        tb.flush()
        print(
            f"[EVAL ep={epoch} upd={step}/{total_updates}] "
            f"dev CER={cer:5.2f}% WER={wer:5.2f}% fps={fps:.2f}{extra_s}{mark}",
            flush=True,
        )

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.time()
        acc_loss, acc_grads = init_acc(params)
        acc_n = 0
        pending_l: list[Array] = []
        pending_g: list[Array] = []
        losses: list[float] = []

        for batch in train_loader:
            rng, step_rng = jax.random.split(rng)
            b_in = (
                jnp.asarray(batch.feats),
                jnp.asarray(batch.feat_lengths),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.target_lengths),
            )
            if cfg.grad_accum == 1:
                params, ema_params, opt_state, loss_a, gnorm_a = single_step(
                    params,
                    ema_params,
                    opt_state,
                    *b_in,
                    step_rng,
                    jnp.int32(global_update),
                )
            else:
                acc_loss, acc_grads = acc_step(
                    acc_loss, acc_grads, params, *b_in, step_rng
                )
                acc_n += 1
                if acc_n < cfg.grad_accum:
                    continue
                params, ema_params, opt_state, loss_a, gnorm_a = apply_acc(
                    params,
                    ema_params,
                    opt_state,
                    acc_loss,
                    acc_grads,
                    jnp.int32(global_update),
                )
                acc_loss, acc_grads = init_acc(params)
                acc_n = 0

            pending_l.append(loss_a)
            pending_g.append(gnorm_a)
            global_update += 1

            need_tb = tb.enabled and (global_update % cfg.tb_log_every == 0)
            need_log = global_update % 200 == 0
            need_eval = cfg.eval_every_updates > 0 and (
                global_update % cfg.eval_every_updates == 0
            )
            reached = global_update >= total_updates
            if not (need_tb or need_log or need_eval or reached):
                continue

            vl = [float(x) for x in jax.device_get(pending_l)]
            vg = [float(x) for x in jax.device_get(pending_g)]
            losses.extend(vl)
            pending_l.clear()
            pending_g.clear()
            lr_val = float(np.asarray(schedule(global_update)))
            if need_tb:
                tb.log_train_step(global_update, vl[-1], vg[-1], lr_val)
                tb.flush()
            if need_log or reached:
                print(
                    f"  [ep={epoch} upd={global_update}/{total_updates} {time.time() - t0:5.1f}s] "
                    f"lr={lr_val:.2e} loss={float(np.mean(losses[-200:])):6.2f} gnorm={vg[-1]:5.2f}",
                    flush=True,
                )
            if need_eval:
                _run_eval(epoch, global_update)
                save_train_state(
                    state_path,
                    params,
                    ema_params,
                    opt_state,
                    rng,
                    epoch - 1,
                    global_update,
                    best_wer,
                )
            if reached:
                break

        if cfg.eval_every > 0 and (
            epoch % cfg.eval_every == 0 or global_update >= total_updates
        ):
            _run_eval(epoch, global_update)
        save_params(workdir / "last.msgpack", ema_params)
        save_train_state(
            state_path,
            params,
            ema_params,
            opt_state,
            rng,
            epoch,
            global_update,
            best_wer,
        )
        if global_update >= total_updates:
            break

    best_path = workdir / "best.msgpack"
    best_params = (
        load_params(best_path, ema_params) if best_path.exists() else ema_params
    )
    for sp_name, tf, tr in test_sets:
        g_cer, g_wer, g_fps = _eval_split(
            model, best_params, tokenizer, tf, tr, mode="greedy"
        )
        b_cer, b_wer, _ = _eval_split(
            model,
            best_params,
            tokenizer,
            tf,
            tr,
            mode="beam",
            beam_size=cfg.beam_size,
        )
        print(
            f"[TEST {sp_name}] Greedy CER={g_cer:.2f}% WER={g_wer:.2f}% fps={g_fps:.2f} | "
            f"Beam-{cfg.beam_size} CER={b_cer:.2f}% WER={b_wer:.2f}%",
            flush=True,
        )

    if cfg.export_on_finish:
        out_dir = export_stablehlo(
            model,
            best_params,
            workdir / "saved_model",
            feat_dim=extractor.feature_dim,
            beam_size=cfg.beam_size,
            spm_model_path=spm_path,
        )
        print(f"Exported StableHLO SavedModel -> {out_dir}", flush=True)
    tb.close()


def _train_bestrq(cfg: BestRQExperiment, resume: bool) -> None:
    workdir = Path(cfg.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    extractor = LogMelFeatureExtractor(cfg.feature_config)
    records = load_librispeech_splits(
        cfg.train_splits, cfg.data_dir, cfg.max_duration_sec
    )
    loader = GrainLibriSpeechDataLoader(
        records,
        tokenizer=_NoOpTokenizer(),
        feature_extractor=extractor,
        batch_size=cfg.batch_size,
        shuffle=True,
        bucket_sort=cfg.bucket_sort,
        drop_last=True,
        speed_factors=cfg.speed_factors,
        seed=cfg.seed,
        time_buckets=cfg.time_buckets,
        target_buckets=(4,),
        read_threads=cfg.read_threads,
    )
    model = BestRQModel(
        encoder=cfg.encoder,
        num_codebooks=cfg.bestrq.num_codebooks,
        codebook_size=cfg.bestrq.codebook_size,
    )
    rng = jax.random.PRNGKey(cfg.seed)
    rng, q_rng, init_rng = jax.random.split(rng, 3)
    quantizer = RandomProjectionQuantizer.create(
        q_rng,
        input_dim=cfg.bestrq.subsampling_factor * cfg.bestrq.input_feat_dim,
        codebook_dim=cfg.bestrq.codebook_dim,
        codebook_size=cfg.bestrq.codebook_size,
        num_codebooks=cfg.bestrq.num_codebooks,
    )
    params = model.init(
        init_rng,
        jnp.zeros((2, 64, extractor.feature_dim), jnp.float32),
        jnp.array([64, 48], jnp.int32),
        deterministic=True,
    )["params"]
    ema_params = params
    optimizer, schedule = build_optimizer(cfg.optimizer, cfg.max_updates)
    opt_state = optimizer.init(params)
    print(
        f"BEST-RQ params={count_parameters(params):,} | updates={cfg.max_updates:,}",
        flush=True,
    )

    epoch, global_update, best_loss = 1, 0, float("inf")
    state_path = workdir / "train_state.msgpack"
    if resume and state_path.exists():
        params, ema_params, opt_state, rng, epoch, global_update, best_loss = (
            load_train_state(state_path, params, ema_params, opt_state, rng)
        )
        print(f"Resumed BEST-RQ from update={global_update}")

    def _metrics_and_grads(
        p: PyTree, feats: Array, feat_lens: Array, step_rng: PRNGKeyArray
    ) -> tuple[tuple[Array, Array], PyTree]:
        m_rng, d_rng = jax.random.split(step_rng)
        targets = quantizer.quantize(
            feats, stride=cfg.bestrq.subsampling_factor, causal=cfg.causal
        )
        masked_f, masked_sub = apply_bestrq_mask(
            feats,
            feat_lens,
            m_rng,
            mask_prob=cfg.bestrq.mask_prob,
            mask_length=cfg.bestrq.mask_length,
            noise_std=cfg.bestrq.noise_std,
            stride=cfg.bestrq.subsampling_factor,
            causal=cfg.causal,
        )

        def _loss(pp: PyTree) -> tuple[Float[Array, ""], Float[Array, ""]]:
            logits, _ = cast(
                tuple[Array, Array],
                model.apply(
                    {"params": pp},
                    masked_f,
                    feat_lens,
                    deterministic=False,
                    rngs={"dropout": d_rng},
                ),
            )
            loss, acc, _ = bestrq_loss(logits, targets, masked_sub)
            return loss, acc

        (loss, acc), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return (loss, acc), grads

    @jax.jit
    def init_acc(p: PyTree) -> tuple[tuple[Array, Array], PyTree]:
        return (jnp.float32(0.0), jnp.float32(0.0)), jax.tree_util.tree_map(
            jnp.zeros_like, p
        )

    @jax.jit
    def acc_step(
        am: tuple[Array, Array],
        ag: PyTree,
        p: PyTree,
        x: Array,
        xl: Array,
        r: PRNGKeyArray,
    ) -> tuple[tuple[Array, Array], PyTree]:
        (loss, acc), grads = _metrics_and_grads(p, x, xl, r)
        return (am[0] + loss, am[1] + acc), jax.tree_util.tree_map(
            jnp.add, ag, grads
        )

    @jax.jit
    def apply_acc(
        p: PyTree,
        ema: PyTree,
        ost: optax.OptState,
        am: tuple[Array, Array],
        ag: PyTree,
        st: Array,
    ) -> tuple[PyTree, PyTree, optax.OptState, Array, Array, Array]:
        inv = jnp.float32(1.0 / float(cfg.grad_accum))
        grads = jax.tree_util.tree_map(lambda g: g * inv, ag)
        gnorm = optax.global_norm(grads)
        updates, new_ost = optimizer.update(grads, ost, p)
        new_p = optax.apply_updates(p, updates)
        return (
            new_p,
            update_ema(ema, new_p, st, cfg.ema_decay),
            new_ost,
            am[0] * inv,
            am[1] * inv,
            gnorm,
        )

    tb = TensorBoardLogger(workdir / "tb" if cfg.tensorboard else None)
    t0 = time.time()
    while global_update < cfg.max_updates:
        acc_m, acc_g = init_acc(params)
        acc_n = 0
        for batch in loader:
            rng, step_rng = jax.random.split(rng)
            acc_m, acc_g = acc_step(
                acc_m,
                acc_g,
                params,
                jnp.asarray(batch.feats),
                jnp.asarray(batch.feat_lengths),
                step_rng,
            )
            acc_n += 1
            if acc_n < cfg.grad_accum:
                continue
            params, ema_params, opt_state, loss_a, acc_a, gnorm_a = apply_acc(
                params,
                ema_params,
                opt_state,
                acc_m,
                acc_g,
                jnp.int32(global_update),
            )
            acc_m, acc_g = init_acc(params)
            acc_n = 0
            global_update += 1

            if (
                global_update % cfg.tb_log_every == 0
                or global_update % 200 == 0
                or global_update >= cfg.max_updates
            ):
                lv, av, gv = (float(loss_a), float(acc_a), float(gnorm_a))
                lr_v = float(np.asarray(schedule(global_update)))
                tb.log_train_step(global_update, lv, gv, lr_v)
                tb.add_scalar("train/masked_acc", av, global_update)
                if global_update % 200 == 0 or global_update >= cfg.max_updates:
                    print(
                        f"  [BEST-RQ upd={global_update}/{cfg.max_updates} {time.time() - t0:6.1f}s] "
                        f"lr={lr_v:.2e} loss={lv:.4f} acc={av * 100:.2f}% gnorm={gv:.2f}",
                        flush=True,
                    )
                    best_loss = min(best_loss, lv)
            if (
                global_update % cfg.save_every_updates == 0
                or global_update >= cfg.max_updates
            ):
                enc_p = cast(dict[str, Any], ema_params)["encoder"]
                save_params(workdir / "encoder.msgpack", enc_p)
                save_train_state(
                    state_path,
                    params,
                    ema_params,
                    opt_state,
                    rng,
                    epoch,
                    global_update,
                    best_loss,
                )
            if global_update >= cfg.max_updates:
                break
        epoch += 1
    tb.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Python experiment config."
    )
    parser.add_argument("config", type=str, help="Path to config .py file.")
    parser.add_argument("--resume", action="store_true", default=False)
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_jax(cfg.xla_cache_dir)
    print(f"JAX devices: {jax.devices()} | config: {args.config}", flush=True)
    if isinstance(cfg, TDTExperiment):
        _train_tdt(cfg, resume=args.resume)
    else:
        _train_bestrq(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
