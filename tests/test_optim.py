"""Tests for step-based LR schedules and optimizers (AdamW, RMSPropW, Muon, AdEMAMix, Lion)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jax_tdt.encoder import build_conformer_encoder
from jax_tdt.joiner import TDTJoiner
from jax_tdt.model import TDTModel
from jax_tdt.optim import (
    OptimConfig,
    build_lr_schedule,
    build_optimizer,
    make_muon_dimension_numbers,
    make_weight_decay_mask,
)
from jax_tdt.predictor import build_stateless_predictor


def _tiny_conformer_tdt(scan_layers: bool) -> TDTModel:
    return TDTModel(
        encoder=build_conformer_encoder(
            d_model=24,
            num_heads=4,
            num_layers=2,
            d_ff=48,
            conv_channels=12,
            conv_kernel_size=3,
            scan_layers=scan_layers,
        ),
        predictor=build_stateless_predictor(vocab_size=16, embed_dim=16),
        joiner=TDTJoiner(vocab_size=16, num_durations=5, joint_dim=24),
        durations=(0, 1, 2, 3, 4),
    )


@pytest.mark.parametrize("lr_schedule", ["cosine", "wsd", "inv_sqrt"])
def test_step_based_lr_schedules(lr_schedule: str) -> None:
    cfg = OptimConfig(
        lr_schedule=lr_schedule,
        lr=2e-3,
        init_lr=1e-6,
        end_lr=1e-5,
        warmup_steps=100,
        decay_steps=200,
    )
    sched = build_lr_schedule(cfg, total_updates=1000)

    lr0 = float(np.asarray(sched(0)))
    lr_peak = float(np.asarray(sched(100)))
    lr_mid = float(np.asarray(sched(500)))
    lr_end = float(np.asarray(sched(1000)))

    assert np.isclose(lr0, 1e-6, rtol=1e-4)
    assert np.isclose(lr_peak, 2e-3, rtol=1e-4)
    if lr_schedule == "wsd":
        assert np.isclose(lr_mid, 2e-3, rtol=1e-4)
        assert np.isclose(float(np.asarray(sched(800))), 2e-3, rtol=1e-4)
        assert np.isclose(lr_end, 1e-5, rtol=1e-3)
    elif lr_schedule == "cosine":
        assert 1e-5 < lr_mid < 2e-3
        assert np.isclose(lr_end, 1e-5, rtol=1e-3)
    else:
        assert np.isclose(lr_mid, 2e-3 * np.sqrt(100.0 / 500.0), rtol=1e-4)
        assert lr_end < lr_mid


@pytest.mark.parametrize("wsd_decay", ["cosine", "linear", "sqrt"])
def test_wsd_cooldown_variants(wsd_decay: str) -> None:
    cfg = OptimConfig(
        lr_schedule="wsd",
        wsd_decay=wsd_decay,
        lr=1e-3,
        end_lr=1e-5,
        warmup_steps=50,
        decay_steps=150,
    )
    sched = build_lr_schedule(cfg, total_updates=500)
    assert np.isclose(float(np.asarray(sched(50))), 1e-3, rtol=1e-4)
    assert np.isclose(float(np.asarray(sched(350))), 1e-3, rtol=1e-4)
    assert 1e-5 < float(np.asarray(sched(425))) < 1e-3
    assert np.isclose(float(np.asarray(sched(500))), 1e-5, rtol=1e-3)


@pytest.mark.parametrize("scan_layers", [False, True])
def test_wd_mask_and_muon_routing(scan_layers: bool) -> None:
    model = _tiny_conformer_tdt(scan_layers)
    params = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 3), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    wd_mask = make_weight_decay_mask(params)
    assert wd_mask["predictor"]["token_embed"]["embedding"] is False
    assert wd_mask["joiner"]["enc_proj"]["kernel"] is True
    assert wd_mask["joiner"]["enc_proj"]["bias"] is False

    muon_dims = make_muon_dimension_numbers(params)
    assert muon_dims["predictor"]["token_embed"]["embedding"] is None
    assert muon_dims["joiner"]["token_head"]["kernel"] is None
    assert muon_dims["joiner"]["duration_head"]["kernel"] is None
    assert muon_dims["joiner"]["enc_proj"]["kernel"] is not None
    if scan_layers:
        assert (
            muon_dims["encoder"]["blocks"]["block"]["ffn1"]["in_proj"]["kernel"]
            is not None
        )
        assert (
            muon_dims["encoder"]["blocks"]["block"]["conv"]["dw_conv"]["kernel"]
            is None
        )


@pytest.mark.parametrize(
    ("opt_name", "momentum", "scan_layers"),
    [
        ("adamw", 0.0, False),
        ("rmspropw", 0.0, False),
        ("rmspropw", 0.9, False),
        ("muon", 0.0, False),
        ("muon", 0.0, True),
        ("ademamix", 0.0, False),
        ("lion", 0.0, False),
    ],
)
def test_all_optimizers_step_cleanly_on_tdt_model(
    opt_name: str,
    momentum: float,
    scan_layers: bool,
) -> None:
    model = _tiny_conformer_tdt(scan_layers)
    params = model.init(
        jax.random.PRNGKey(1),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 3), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    ocfg = OptimConfig(
        optimizer=opt_name,
        lr_schedule="wsd",
        lr=1e-3,
        warmup_steps=10,
        decay_steps=20,
        momentum=momentum,
        weight_decay=1e-2,
        wd_mask_2d=True,
    )
    tx, _ = build_optimizer(ocfg, total_updates=100)
    state = tx.init(params)

    # Pure RMSPropW should only track 1 accumulator (nu) instead of 2 (mu + nu)
    if opt_name == "rmspropw" and momentum == 0.0:
        rms_leaves = sum(
            x.size
            for x in jax.tree_util.tree_leaves(state)
            if hasattr(x, "size")
        )
        param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
        assert (
            rms_leaves < param_count + 100
        )  # 1x param count (+ small scalar counters)

    grads = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 0.1, params)
    for _ in range(3):
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)

    assert all(
        bool(jnp.all(jnp.isfinite(p)))
        for p in jax.tree_util.tree_leaves(params)
    )
