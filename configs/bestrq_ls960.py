"""960h LibriSpeech BEST-RQ self-supervised encoder pretraining (Muon + WSD)."""

from __future__ import annotations

import jax.numpy as jnp

from jax_tdt.bestrq import BestRQConfig
from jax_tdt.config import BestRQExperiment
from jax_tdt.encoder import build_conformer_encoder
from jax_tdt.optim import OptimConfig


def get_config() -> BestRQExperiment:
    """Return 960h causal BEST-RQ pretraining config (switch causal=False for bidir)."""
    return BestRQExperiment(
        workdir="checkpoints/bestrq_ls960_causal",
        data_dir="data/librispeech",
        encoder=build_conformer_encoder(
            d_model=192,
            num_heads=4,
            num_layers=8,
            d_ff=768,
            conv_channels=48,
            conv_kernel_size=9,
            subsampling_factor=8,
            dropout_rate=0.1,
            causal=True,
            left_context=32,
            use_rope=True,
            dtype=jnp.bfloat16,
        ),
        bestrq=BestRQConfig(
            num_codebooks=4,
            codebook_size=4096,
            codebook_dim=16,
            mask_prob=0.015,
            mask_length=40,
            noise_std=0.1,
            subsampling_factor=8,
        ),
        optimizer=OptimConfig(
            optimizer="muon",
            lr_schedule="wsd",
            lr=2e-3,
            end_lr=1e-5,
            warmup_steps=2000,
            decay_steps=5000,
            weight_decay=1e-2,
            muon_consistent_rms=0.2,
            adam_lr_ratio=0.67,
        ),
        causal=True,
        batch_size=32,
        grad_accum=2,
        max_updates=25000,
        save_every_updates=5000,
    )
