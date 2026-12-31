"""Full 960h LibriSpeech streaming Conformer + Stateless HAT-TDT (Muon + WSD)."""

from __future__ import annotations

import dataclasses

from jax_tdt import config, optim
import ls100_streaming


def get_config() -> config.TDTExperiment:
    """Override the 100h streaming recipe for full 960h training."""
    base = ls100_streaming.get_config()
    return dataclasses.replace(
        base,
        workdir="checkpoints/ls960_streaming",
        train_splits=("train-clean-100", "train-clean-360", "train-other-500"),
        optimizer=optim.OptimConfig(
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
