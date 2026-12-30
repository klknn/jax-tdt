"""LibriSpeech 100h streaming Conformer + Stateless HAT-TDT (Muon + WSD)."""

from __future__ import annotations

import jax.numpy as jnp

from jax_tdt.config import TDTExperiment
from jax_tdt.encoder import build_conformer_encoder
from jax_tdt.features import SpecAugment
from jax_tdt.joiner import TDTJoiner
from jax_tdt.model import TDTModel
from jax_tdt.optim import OptimConfig
from jax_tdt.predictor import build_stateless_predictor


def build_streaming_hat_model(vocab_size: int) -> TDTModel:
    """7.29M streaming 8L Causal Conformer (8x, RoPE, bf16) + Stateless HAT."""
    return TDTModel(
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
        predictor=build_stateless_predictor(
            vocab_size=vocab_size,
            embed_dim=64,
            context_size=2,
            dtype=jnp.bfloat16,
        ),
        joiner=TDTJoiner(
            vocab_size=vocab_size,
            num_durations=5,
            joint_dim=256,
            dropout_rate=0.1,
            dtype=jnp.bfloat16,
        ),
        durations=(0, 1, 2, 3, 4),
        hat=True,
    )


def get_config() -> TDTExperiment:
    """Return the LibriSpeech train-clean-100 streaming HAT-TDT config."""
    return TDTExperiment(
        workdir="checkpoints/ls100_streaming",
        data_dir="data/librispeech",
        dataset="librispeech",
        train_splits=("train-clean-100",),
        dev_split="dev-clean",
        extra_dev_split="dev-other",
        test_splits=("test-clean", "test-other"),
        spm_vocab_size=512,
        build_model=build_streaming_hat_model,
        optimizer=OptimConfig(
            optimizer="muon",
            lr_schedule="wsd",
            lr=3e-3,
            end_lr=1e-5,
            warmup_steps=1500,
            decay_steps=1500,
            weight_decay=1e-2,
            muon_consistent_rms=0.2,
            adam_lr_ratio=0.67,
        ),
        feature_augment=SpecAugment(freq_mask_param=27, time_mask_param=70),
        batch_size=16,
        grad_accum=2,
        max_updates=7000,
        ema_decay=0.999,
        sigma=0.05,
        eval_every_updates=1000,
        eval_max_utts=200,
    )
