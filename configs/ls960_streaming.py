"""Full 960h LibriSpeech streaming Conformer + Stateless HAT-TDT (Muon + WSD)."""

from __future__ import annotations

from dataclasses import replace

from jax_tdt.config import TDTExperiment
from jax_tdt.optim import OptimConfig
from ls100_streaming import get_config as base_config


def get_config() -> TDTExperiment:
    """Override the 100h streaming recipe for full 960h training."""
    base = base_config()
    return replace(
        base,
        workdir="checkpoints/ls960_streaming",
        train_splits=("train-clean-100", "train-clean-360", "train-other-500"),
        optimizer=OptimConfig(
            optimizer="muon",
            lr_schedule="wsd",
            lr=3e-3,
            end_lr=1e-5,
            warmup_steps=3000,
            decay_steps=15000,
            weight_decay=1e-2,
            muon_consistent_rms=0.2,
            adam_lr_ratio=0.67,
        ),
        max_updates=100000,
        eval_every_updates=5000,
    )
