"""Lingvo-style Python experiment configs and path-based config loader."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import importlib.util
import os
import pathlib
import sys

from jax_tdt import bestrq, features, model, optim, protocols


@dataclasses.dataclass(frozen=True)
class TDTExperiment:
    """Self-contained Python config for TDT / HAT-TDT training & export."""

    workdir: str
    data_dir: str
    build_model: Callable[[int], model.TDTModel]
    optimizer: optim.OptimConfig = dataclasses.field(
        default_factory=optim.OptimConfig
    )
    feature_config: features.FeatureConfig = dataclasses.field(
        default_factory=features.FeatureConfig
    )
    feature_augment: protocols.FeatureAugment = dataclasses.field(
        default_factory=features.SpecAugment
    )

    # Dataset ("librispeech" or "an4")
    dataset: str = "librispeech"
    train_splits: tuple[str, ...] = ("train-clean-100",)
    dev_split: str = "dev-clean"
    extra_dev_split: str | None = None
    test_splits: tuple[str, ...] = ("test-clean",)
    spm_vocab_size: int = 512
    spm_type: str = "bpe"
    val_speakers: int = 5
    max_duration_sec: float = 16.7
    speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1)

    # Batching & bucketing
    batch_size: int = 16
    grad_accum: int = 2
    bucket_sort: bool = True
    read_threads: int = 8
    time_buckets: tuple[int, ...] = (768, 1280, 1600, 1920)
    target_buckets: tuple[int, ...] = (80, 112, 144)

    # Optimization & TDT loss
    epochs: int = 50
    max_updates: int | None = None
    ema_decay: float = 0.999
    sigma: float = 0.05
    fastemit_lambda: float = 0.0

    # Pretrained encoder transfer (e.g. BEST-RQ encoder.msgpack)
    init_encoder_from: str | None = None
    freeze_encoder_steps: int = 0
    encoder_lr_scale: float = 1.0

    # Evaluation, export & runtime
    eval_every: int = 1
    eval_every_updates: int = 0
    eval_max_utts: int | None = 200
    beam_size: int = 8
    export_on_finish: bool = True
    tensorboard: bool = True
    tb_log_every: int = 25
    xla_cache_dir: str | None = ".cache/jax_xla"
    seed: int = 42


@dataclasses.dataclass(frozen=True)
class BestRQExperiment:
    """Self-contained Python config for BEST-RQ self-supervised pretraining."""

    workdir: str
    data_dir: str
    encoder: protocols.Encoder
    bestrq: bestrq.BestRQConfig = dataclasses.field(
        default_factory=bestrq.BestRQConfig
    )
    optimizer: optim.OptimConfig = dataclasses.field(
        default_factory=optim.OptimConfig
    )
    feature_config: features.FeatureConfig = dataclasses.field(
        default_factory=features.FeatureConfig
    )

    train_splits: tuple[str, ...] = (
        "train-clean-100",
        "train-clean-360",
        "train-other-500",
    )
    max_duration_sec: float = 16.7
    speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1)
    causal: bool = True

    batch_size: int = 32
    grad_accum: int = 2
    max_updates: int = 25000
    ema_decay: float = 0.999
    bucket_sort: bool = True
    read_threads: int = 8
    time_buckets: tuple[int, ...] = (768, 1280, 1600, 1920)

    save_every_updates: int = 5000
    tensorboard: bool = True
    tb_log_every: int = 25
    xla_cache_dir: str | None = ".cache/jax_xla"
    seed: int = 42


ExperimentConfig = TDTExperiment | BestRQExperiment


def load_config(path: str | os.PathLike[str]) -> ExperimentConfig:
    """Load an experiment config by calling `get_config()` from a `.py` file."""
    cfg_path = pathlib.Path(path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    parent_dir = str(cfg_path.parent)
    added_sys_path = parent_dir not in sys.path
    if added_sys_path:
        sys.path.insert(0, parent_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            f"_jax_tdt_cfg_{cfg_path.stem}", cfg_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to import config module: {cfg_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if added_sys_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)

    get_cfg = getattr(module, "get_config", None)
    if not callable(get_cfg):
        raise ValueError(f"{cfg_path} must define a callable `get_config()`.")
    cfg = get_cfg()
    if not isinstance(cfg, (TDTExperiment, BestRQExperiment)):
        raise TypeError(
            f"{cfg_path}: get_config() must return TDTExperiment or "
            f"BestRQExperiment, got {type(cfg).__name__}"
        )
    return cfg
