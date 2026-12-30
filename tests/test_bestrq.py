"""Tests for BEST-RQ random-projection quantizer, span masking, model, and loss."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_tdt.bestrq import (
    BestRQModel,
    RandomProjectionQuantizer,
    apply_bestrq_mask,
    bestrq_loss,
)
from jax_tdt.encoder import build_conformer_encoder


def test_random_projection_quantizer_shapes_and_norm() -> None:
    rpq = RandomProjectionQuantizer.create(
        jax.random.PRNGKey(0),
        input_dim=8 * 80,
        codebook_dim=16,
        codebook_size=64,
        num_codebooks=4,
    )
    assert rpq.proj_matrix.shape == (4, 640, 16)
    assert rpq.codebook.shape == (4, 64, 16)
    norms = np.asarray(jnp.linalg.norm(rpq.codebook, axis=-1))
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5, atol=1e-5)

    feats = jax.random.normal(
        jax.random.PRNGKey(1), (2, 64, 80), dtype=jnp.float32
    )
    codes = rpq.quantize(feats, stride=8)
    assert codes.shape == (2, 4, 8)
    assert codes.dtype == jnp.int32
    assert int(jnp.min(codes)) >= 0
    assert int(jnp.max(codes)) < 64
    # Deterministic lookup on identical inputs
    codes2 = rpq.quantize(feats, stride=8)
    np.testing.assert_array_equal(np.asarray(codes), np.asarray(codes2))


def test_apply_bestrq_mask_respects_padding_and_span() -> None:
    feats = jnp.ones((2, 160, 16), dtype=jnp.float32) * 5.0
    lens = jnp.array([160, 96], dtype=jnp.int32)
    masked_feats, masked_sub = apply_bestrq_mask(
        feats,
        lens,
        jax.random.PRNGKey(7),
        mask_prob=0.05,
        mask_length=24,
        noise_std=0.1,
        stride=8,
    )
    assert masked_feats.shape == (2, 160, 16)
    assert masked_sub.shape == (2, 20)
    # Padded tail of utterance 1 (frames 96..159) must stay strictly zero and unmasked
    np.testing.assert_array_equal(np.asarray(masked_feats[1, 96:, :]), 0.0)
    assert not bool(jnp.any(masked_sub[1, 12:]))
    # At least some valid subsampled frames should be masked
    assert bool(jnp.any(masked_sub[0]))


@pytest.mark.parametrize("causal", [True, False])
def test_bestrq_model_forward_and_jit_grad(causal: bool) -> None:
    enc = build_conformer_encoder(
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        conv_channels=16,
        conv_kernel_size=5,
        subsampling_factor=8,
        causal=causal,
        left_context=8 if causal else None,
        dtype=jnp.bfloat16,
    )
    model = BestRQModel(
        encoder=enc, num_codebooks=2, codebook_size=32, dtype=jnp.bfloat16
    )
    rpq = RandomProjectionQuantizer.create(
        jax.random.PRNGKey(0),
        input_dim=8 * 16,
        codebook_dim=8,
        codebook_size=32,
        num_codebooks=2,
    )

    feats = jax.random.normal(
        jax.random.PRNGKey(2), (2, 128, 16), dtype=jnp.float32
    )
    lens = jnp.array([128, 96], dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(3), feats, lens, deterministic=True)[
        "params"
    ]
    assert all(
        p.dtype == jnp.float32 for p in jax.tree_util.tree_leaves(params)
    )

    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        targets = rpq.quantize(feats, stride=8, causal=causal)
        m_feats, m_sub = apply_bestrq_mask(
            feats,
            lens,
            jax.random.PRNGKey(4),
            mask_prob=0.05,
            mask_length=24,
            stride=8,
            causal=causal,
        )
        logits, _ = cast(
            tuple[jax.Array, jax.Array],
            model.apply(
                {"params": p},
                m_feats,
                lens,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(5)},
            ),
        )
        loss, _, _ = bestrq_loss(logits, targets, m_sub)
        return loss

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
    )
