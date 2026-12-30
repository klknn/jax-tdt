"""Tests for checkpoint and resumable training-state serialization."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_tdt.checkpoint import (
    load_checkpoint,
    load_train_state,
    save_checkpoint,
    save_train_state,
)
from jax_tdt.data import CharTokenizer
from jax_tdt.features import FeatureConfig
from jax_tdt.model import TDTConfig, build_tdt_model
from jax_tdt.tokenizer import SentencePieceTokenizer


def _tiny_cfg(vocab_size: int) -> TDTConfig:
    return TDTConfig(
        vocab_size=vocab_size,
        blank_id=0,
        durations=(0, 1, 2),
        d_model=16,
        num_heads=2,
        num_layers=1,
        d_ff=32,
        conv_channels=8,
        causal=True,
        left_context=8,
        right_context=None,
        pred_embed_dim=8,
        pred_context_size=2,
        joint_dim=16,
    )


def test_checkpoint_roundtrip_char_tokenizer(tmp_path: Path) -> None:
    tok = CharTokenizer()
    cfg = _tiny_cfg(tok.vocab_size)
    feat_cfg = FeatureConfig(n_mels=16)
    model = build_tdt_model(cfg)

    params = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    ckpt_path = tmp_path / "an4_best.msgpack"
    save_checkpoint(
        ckpt_path, params, cfg, feat_cfg, {"epoch": 3, "val_cer": 4.2}
    )

    loaded = load_checkpoint(ckpt_path)
    assert isinstance(loaded.tokenizer, CharTokenizer)
    assert loaded.spm_model_path is None
    assert loaded.model_config == cfg
    assert loaded.feature_config == feat_cfg
    assert loaded.metadata == {"epoch": 3, "val_cer": 4.2}

    for orig, rest in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(loaded.params),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(orig), np.asarray(rest), atol=0.0)


def test_checkpoint_roundtrip_sentencepiece_and_relocation(
    tmp_path: Path,
) -> None:
    corpus = [
        "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
        "STREAMING TOKEN AND DURATION TRANSDUCER IN JAX",
        "LIBRISPEECH BENCHMARK EVALUATION PIPELINE",
    ] * 10
    spm_prefix = tmp_path / "run_a" / "spm_bpe_32"
    tok = SentencePieceTokenizer.train(
        corpus, model_prefix=spm_prefix, vocab_size=32
    )

    cfg = _tiny_cfg(tok.vocab_size)
    feat_cfg = FeatureConfig(n_mels=16)
    model = build_tdt_model(cfg)
    params = model.init(
        jax.random.PRNGKey(1),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    ckpt_path = tmp_path / "run_a" / "best.msgpack"
    save_checkpoint(
        ckpt_path,
        params,
        cfg,
        feat_cfg,
        {"epoch": 5, "dev_greedy_wer": 12.5},
        spm_model_path=tok.model_path,
    )

    loaded = load_checkpoint(ckpt_path)
    assert isinstance(loaded.tokenizer, SentencePieceTokenizer)
    assert loaded.tokenizer.vocab_size == tok.vocab_size
    assert loaded.tokenizer.encode("THE QUICK FOX") == tok.encode(
        "THE QUICK FOX"
    )

    # Simulate relocating checkpoint + spm model to a new directory
    reloc_dir = tmp_path / "run_b"
    reloc_dir.mkdir()
    for fname in ("best.msgpack", "best.json", "spm_bpe_32.model"):
        (reloc_dir / fname).write_bytes(
            (tmp_path / "run_a" / fname).read_bytes()
        )
    (tmp_path / "run_a" / "spm_bpe_32.model").unlink()

    loaded_reloc = load_checkpoint(reloc_dir / "best.msgpack")
    assert isinstance(loaded_reloc.tokenizer, SentencePieceTokenizer)
    assert loaded_reloc.spm_model_path == reloc_dir / "spm_bpe_32.model"
    assert loaded_reloc.tokenizer.encode("THE QUICK FOX") == tok.encode(
        "THE QUICK FOX"
    )


def test_train_state_save_and_resume_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_cfg(vocab_size=28)
    model = build_tdt_model(cfg)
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
    # Run one dummy update so optimizer moments are non-zero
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

    fresh_params = jax.tree_util.tree_map(jnp.zeros_like, params)
    fresh_opt_state = optimizer.init(fresh_params)
    r_params, r_ema, r_opt, r_rng, meta = load_train_state(
        state_path,
        fresh_params,
        fresh_params,
        fresh_opt_state,
        jax.random.PRNGKey(0),
    )

    assert meta["epoch"] == 4
    assert meta["global_update"] == 1234
    assert meta["best_metric"] == 18.25
    np.testing.assert_array_equal(np.asarray(r_rng), np.asarray(rng))
    for a, b in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(r_params),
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


def test_checkpoint_roundtrip_scanned_remat_model(tmp_path: Path) -> None:
    tok = CharTokenizer()
    cfg = TDTConfig(
        vocab_size=tok.vocab_size,
        blank_id=0,
        durations=(0, 1, 2),
        encoder_type="conformer",
        d_model=16,
        num_heads=2,
        num_layers=3,
        d_ff=32,
        conv_channels=8,
        conv_kernel_size=3,
        causal=True,
        left_context=4,
        scan_layers=True,
        remat=True,
        pred_embed_dim=8,
        pred_context_size=2,
        joint_dim=16,
        hat=True,
    )
    feat_cfg = FeatureConfig(n_mels=16)
    model = build_tdt_model(cfg)
    params = model.init(
        jax.random.PRNGKey(11),
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 3), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    ckpt_path = tmp_path / "scanned_best.msgpack"
    save_checkpoint(ckpt_path, params, cfg, feat_cfg, {"epoch": 1})
    loaded = load_checkpoint(ckpt_path)
    assert loaded.model_config == cfg
    for orig, rest in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(loaded.params),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(orig), np.asarray(rest), atol=0.0)
