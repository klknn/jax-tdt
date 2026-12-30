"""AN4 character-level 6L Transformer + Stateless TDT baseline config."""

from __future__ import annotations

from jax_tdt.config import TDTExperiment
from jax_tdt.encoder import build_transformer_encoder
from jax_tdt.features import SpecAugment
from jax_tdt.joiner import TDTJoiner
from jax_tdt.model import TDTModel
from jax_tdt.optim import OptimConfig
from jax_tdt.predictor import build_stateless_predictor


def _build_model(vocab_size: int) -> TDTModel:
    return TDTModel(
        encoder=build_transformer_encoder(
            d_model=192,
            num_heads=4,
            num_layers=6,
            d_ff=768,
            conv_channels=64,
            dropout_rate=0.15,
        ),
        predictor=build_stateless_predictor(
            vocab_size=vocab_size, embed_dim=64, context_size=2
        ),
        joiner=TDTJoiner(
            vocab_size=vocab_size,
            num_durations=5,
            joint_dim=256,
            dropout_rate=0.15,
        ),
        durations=(0, 1, 2, 3, 4),
    )


def get_config() -> TDTExperiment:
    """Return the AN4 baseline experiment config."""
    return TDTExperiment(
        workdir="checkpoints/an4",
        data_dir="data",
        dataset="an4",
        build_model=_build_model,
        optimizer=OptimConfig(
            optimizer="adamw",
            lr_schedule="cosine",
            lr=1.5e-3,
            weight_decay=1e-2,
            warmup_ratio=0.08,
        ),
        feature_augment=SpecAugment(freq_mask_param=15, time_mask_param=30),
        batch_size=16,
        grad_accum=1,
        epochs=50,
        ema_decay=0.995,
        sigma=0.02,
        eval_every=10,
        eval_max_utts=None,
    )
