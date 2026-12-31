"""LibriLight 1h bidirectional BEST-RQ fine-tuning (BPE-64, Muon + WSD)."""

from __future__ import annotations

import jax.numpy as jnp

from jax_tdt import config, encoder, features, joiner, model, optim, predictor


def _build_bidir_model(vocab_size: int) -> model.TDTModel:
    return model.TDTModel(
        encoder=encoder.build_conformer_encoder(
            d_model=192,
            num_heads=4,
            num_layers=8,
            d_ff=768,
            conv_channels=48,
            conv_kernel_size=9,
            subsampling_factor=8,
            dropout_rate=0.2,
            causal=False,
            left_context=256,
            use_rope=True,
            dtype=jnp.bfloat16,
        ),
        predictor=predictor.build_stateless_predictor(
            vocab_size=vocab_size,
            embed_dim=128,
            context_size=2,
            dtype=jnp.bfloat16,
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=vocab_size,
            num_durations=5,
            joint_dim=256,
            dropout_rate=0.2,
            dtype=jnp.bfloat16,
        ),
        durations=(0, 1, 2, 3, 4),
        hat=True,
    )


def get_config() -> config.TDTExperiment:
    """Return LibriLight 1h fine-tuning config initialized from BEST-RQ."""
    return config.TDTExperiment(
        workdir="checkpoints/librilight_1h_ft",
        data_dir="data/librispeech",
        dataset="librispeech",
        train_splits=("data/librilight/librispeech_finetuning/1h",),
        dev_split="dev-clean",
        extra_dev_split="dev-other",
        test_splits=("test-clean",),
        spm_vocab_size=64,
        build_model=_build_bidir_model,
        optimizer=optim.OptimConfig(
            optimizer="muon",
            lr_schedule="wsd",
            lr=2e-3,
            end_lr=1e-5,
            warmup_steps=400,
            decay_steps=800,
            weight_decay=1e-2,
            muon_consistent_rms=0.2,
            adam_lr_ratio=0.67,
        ),
        feature_augment=features.SpecAugment(
            freq_mask_param=27, time_mask_param=70
        ),
        batch_size=8,
        grad_accum=1,
        max_updates=2500,
        ema_decay=0.995,
        sigma=0.05,
        init_encoder_from="checkpoints/bestrq_ls960_bidir_muon/encoder.msgpack",
        freeze_encoder_steps=200,
        encoder_lr_scale=0.3,
        eval_every=0,
        eval_every_updates=500,
        eval_max_utts=200,
    )
