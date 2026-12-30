"""Tests for msgpack checkpoints, Python config loading, and StableHLO export."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jax_tdt.checkpoint import (
    load_params,
    load_train_state,
    save_params,
    save_train_state,
)
from jax_tdt.config import BestRQExperiment, TDTExperiment, load_config
from jax_tdt.data import CharTokenizer
from jax_tdt.decoding import decode_dataset
from jax_tdt.encoder import build_conformer_encoder, build_transformer_encoder
from jax_tdt.export import export_stablehlo, load_stablehlo
from jax_tdt.joiner import TDTJoiner
from jax_tdt.model import TDTModel
from jax_tdt.predictor import build_stateless_predictor
from jax_tdt.tokenizer import SentencePieceTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_model(
    vocab_size: int = 28,
    *,
    scan_layers: bool = False,
    hat: bool = False,
) -> TDTModel:
    return TDTModel(
        encoder=build_conformer_encoder(
            d_model=16,
            num_heads=2,
            num_layers=2,
            d_ff=32,
            conv_channels=8,
            conv_kernel_size=3,
            subsampling_factor=4,
            causal=True,
            left_context=4,
            scan_layers=scan_layers,
            remat=scan_layers,
        ),
        predictor=build_stateless_predictor(
            vocab_size=vocab_size, embed_dim=8, context_size=2
        ),
        joiner=TDTJoiner(vocab_size=vocab_size, num_durations=3, joint_dim=16),
        durations=(0, 1, 2),
        hat=hat,
    )


@pytest.mark.parametrize("scan_layers", [False, True])
def test_params_msgpack_roundtrip(tmp_path: Path, scan_layers: bool) -> None:
    model = _tiny_model(scan_layers=scan_layers, hat=True)
    params = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    ckpt_path = tmp_path / "best.msgpack"
    save_params(ckpt_path, params)
    assert not ckpt_path.with_suffix(".json").exists()

    fresh = jax.tree_util.tree_map(jnp.zeros_like, params)
    loaded = load_params(ckpt_path, fresh)
    for orig, rest in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(loaded),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(orig), np.asarray(rest), atol=0.0)


def test_train_state_msgpack_roundtrip(tmp_path: Path) -> None:
    model = _tiny_model()
    rng = jax.random.PRNGKey(9)
    params = model.init(
        rng,
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=jnp.int32),
        deterministic=True,
    )["params"]
    ema_params = jax.tree_util.tree_map(lambda x: x * 0.9, params)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(1e-3))
    opt_state = optimizer.init(params)
    fake_grads = jax.tree_util.tree_map(jnp.ones_like, params)
    updates, opt_state = optimizer.update(fake_grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    state_path = tmp_path / "train_state.msgpack"
    save_train_state(
        state_path,
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        rng=rng,
        epoch=4,
        global_update=1234,
        best_metric=18.25,
    )
    assert not state_path.with_suffix(".json").exists()

    fresh = jax.tree_util.tree_map(jnp.zeros_like, params)
    r_p, r_ema, r_opt, r_rng, ep, upd, best = load_train_state(
        state_path, fresh, fresh, optimizer.init(fresh), jax.random.PRNGKey(0)
    )
    assert (ep, upd) == (4, 1234)
    assert np.isclose(best, 18.25)
    np.testing.assert_array_equal(np.asarray(r_rng), np.asarray(rng))
    for a, b in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(r_p),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0)
    for a, b in zip(
        jax.tree_util.tree_leaves(ema_params),
        jax.tree_util.tree_leaves(r_ema),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0)
    for a, b in zip(
        jax.tree_util.tree_leaves(opt_state),
        jax.tree_util.tree_leaves(r_opt),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0)


@pytest.mark.parametrize(
    ("name", "expected_cls"),
    [
        ("an4.py", TDTExperiment),
        ("ls100_streaming.py", TDTExperiment),
        ("ls960_streaming.py", TDTExperiment),
        ("bestrq_ls960.py", BestRQExperiment),
        ("librilight_1h_ft.py", TDTExperiment),
    ],
)
def test_load_lingvo_style_python_configs(
    name: str, expected_cls: type
) -> None:
    cfg = load_config(_REPO_ROOT / "configs" / name)
    assert isinstance(cfg, expected_cls)
    if isinstance(cfg, TDTExperiment):
        model = cfg.build_model(32)
        assert isinstance(model, TDTModel)
        assert model.vocab_size == 32


@pytest.mark.parametrize("use_spm", [False, True])
def test_stablehlo_export_and_inference_matches_flax(
    tmp_path: Path, use_spm: bool
) -> None:
    if use_spm:
        corpus = [
            "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
            "STABLEHLO EXPORT FOR TOKEN AND DURATION TRANSDUCER",
        ] * 10
        tok = SentencePieceTokenizer.train(
            corpus, model_prefix=tmp_path / "spm", vocab_size=32
        )
        spm_path: Path | None = tok.model_path
    else:
        tok = CharTokenizer()
        spm_path = None

    model = TDTModel(
        encoder=build_transformer_encoder(
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            conv_channels=8,
            causal=True,
            left_context=4,
        ),
        predictor=build_stateless_predictor(
            vocab_size=tok.vocab_size, embed_dim=8, context_size=2
        ),
        joiner=TDTJoiner(
            vocab_size=tok.vocab_size, num_durations=3, joint_dim=16
        ),
        durations=(0, 1, 2),
        hat=True,
    )
    rng = jax.random.PRNGKey(31)
    params = model.init(
        rng,
        jnp.zeros((1, 32, 16), jnp.float32),
        jnp.array([32], jnp.int32),
        jnp.ones((1, 3), jnp.int32),
        deterministic=True,
    )["params"]

    saved_dir = export_stablehlo(
        model,
        params,
        tmp_path / "saved_model",
        feat_dim=16,
        beam_size=4,
        max_symbols_per_step=5,
        max_output_len=64,
        spm_model_path=spm_path,
        platforms=("cpu",),
        save_mlir=True,
    )
    assert (saved_dir / "greedy.stablehlo").is_file()
    assert (saved_dir / "beam.stablehlo").is_file()
    assert (saved_dir / "greedy.mlir").is_file()

    # Dynamic batch & time test with 3 variable-length utterances
    feats_list = [
        np.asarray(
            jax.random.normal(jax.random.PRNGKey(10 + i), (20 + 8 * i, 16))
        )
        for i in range(3)
    ]

    for mode in ("greedy", "beam"):
        flax_ids, _ = decode_dataset(
            model,
            params,
            feats_list,
            mode=mode,
            beam_size=4,
            max_symbols_per_step=5,
        )
        flax_hyps = [tok.decode(ids) for ids in flax_ids]

        asr = load_stablehlo(saved_dir, mode=mode)
        shlo_hyps = asr.decode_utterances(feats_list, batch_size=2)
        assert shlo_hyps == flax_hyps
