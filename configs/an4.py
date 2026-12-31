"""AN4 character-level 6L Transformer + Stateless TDT baseline config."""

from __future__ import annotations

from jax_tdt import config, encoder, features, joiner, model, optim, predictor


def _build_model(vocab_size: int) -> model.TDTModel:
    return model.TDTModel(
        encoder=encoder.build_transformer_encoder(
            d_model=192,
            num_heads=4,
            num_layers=6,
            d_ff=768,
            conv_channels=64,
            dropout_rate=0.15,
        ),
        predictor=predictor.build_stateless_predictor(
            vocab_size=vocab_size, embed_dim=64, context_size=2
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=vocab_size,
            num_durations=5,
            joint_dim=256,
            dropout_rate=0.15,
        ),
        durations=(0, 1, 2, 3, 4),
    )


def get_config() -> config.TDTExperiment:
    """Return the AN4 baseline experiment config."""
    return config.TDTExperiment(
        workdir="checkpoints/an4",
        data_dir="data",
        dataset="an4",
        build_model=_build_model,
        optimizer=optim.OptimConfig(
            optimizer="adamw",
            lr_schedule="cosine",
            lr=1.5e-3,
            weight_decay=1e-2,
            warmup_ratio=0.08,
        ),
        feature_augment=features.SpecAugment(
            freq_mask_param=15, time_mask_param=30
        ),
        batch_size=16,
        grad_accum=1,
        epochs=50,
        ema_decay=0.995,
        sigma=0.02,
        eval_every=10,
        eval_max_utts=None,
    )
