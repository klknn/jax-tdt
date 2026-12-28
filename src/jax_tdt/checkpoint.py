"""Checkpoint and training-state serialization utilities for TDT models."""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.serialization as serialization
import jax
import jax.numpy as jnp

from jax_tdt.data import CharTokenizer
from jax_tdt.features import FeatureConfig
from jax_tdt.model import TDTConfig, TDTModel, build_tdt_model
from jax_tdt.protocols import TokenizerProtocol
from jax_tdt.tokenizer import SentencePieceTokenizer
from jax_tdt.types import PRNGKeyArray, PyTree


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Deserialized TDT model, parameters, configs, tokenizer, and metadata."""

    model: TDTModel
    model_config: TDTConfig
    feature_config: FeatureConfig
    params: PyTree
    tokenizer: TokenizerProtocol
    spm_model_path: Path | None
    metadata: dict[str, Any]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def save_checkpoint(
    path: str | os.PathLike[str],
    params: PyTree,
    model_config: TDTConfig,
    feature_config: FeatureConfig,
    metadata: dict[str, Any],
    spm_model_path: str | os.PathLike[str] | None = None,
) -> None:
    """Atomically save model parameters (.msgpack) and config/metadata (.json)."""
    ckpt_path = Path(path)
    _atomic_write_bytes(ckpt_path, serialization.to_bytes(params))

    payload: dict[str, Any] = {
        "model_config": dataclasses.asdict(model_config),
        "feature_config": dataclasses.asdict(feature_config),
        "metadata": metadata,
    }
    if spm_model_path is not None:
        payload["spm_model"] = str(spm_model_path)

    _atomic_write_json(ckpt_path.with_suffix(".json"), payload)


def _resolve_tokenizer(
    ckpt_path: Path,
    meta: dict[str, Any],
    spm_model_override: str | os.PathLike[str] | None = None,
) -> tuple[TokenizerProtocol, Path | None]:
    if spm_model_override is not None:
        spm_path = Path(spm_model_override)
        return SentencePieceTokenizer(spm_path), spm_path

    raw_spm = meta.get("spm_model")
    if raw_spm is not None:
        candidate = Path(str(raw_spm))
        if not candidate.exists():
            sibling = ckpt_path.parent / candidate.name
            if sibling.exists():
                candidate = sibling
        return SentencePieceTokenizer(candidate), candidate

    return CharTokenizer(), None


def load_checkpoint(
    path: str | os.PathLike[str],
    spm_model_override: str | os.PathLike[str] | None = None,
) -> LoadedCheckpoint:
    """Load a saved TDT model checkpoint, configs, and matching tokenizer."""
    ckpt_path = Path(path)
    meta_path = ckpt_path.with_suffix(".json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mcfg_dict = dict(meta["model_config"])
    mcfg_dict["durations"] = tuple(int(d) for d in mcfg_dict["durations"])
    model_cfg = TDTConfig(**mcfg_dict)
    feature_cfg = FeatureConfig(**meta["feature_config"])

    tokenizer, spm_path = _resolve_tokenizer(
        ckpt_path, meta, spm_model_override=spm_model_override
    )
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size={tokenizer.vocab_size} does not match "
            f"checkpoint vocab_size={model_cfg.vocab_size}"
        )

    model = build_tdt_model(model_cfg)
    dummy_feats = jnp.zeros((1, 32, feature_cfg.n_mels), dtype=jnp.float32)
    dummy_lens = jnp.array([32], dtype=jnp.int32)
    dummy_targets = jnp.ones((1, 4), dtype=jnp.int32)
    init_params = model.init(
        jax.random.PRNGKey(0),
        dummy_feats,
        dummy_lens,
        dummy_targets,
        deterministic=True,
    )["params"]

    with open(ckpt_path, "rb") as f:
        params = serialization.from_bytes(init_params, f.read())

    return LoadedCheckpoint(
        model=model,
        model_config=model_cfg,
        feature_config=feature_cfg,
        params=params,
        tokenizer=tokenizer,
        spm_model_path=spm_path,
        metadata=dict(meta.get("metadata", {})),
    )


def save_train_state(
    path: str | os.PathLike[str],
    params: PyTree,
    ema_params: PyTree,
    opt_state: Any,
    rng: PRNGKeyArray,
    epoch: int,
    global_update: int,
    best_metric: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomically save full resumable training state (params, EMA, optimizer, RNG)."""
    state_path = Path(path)
    state_tree = {
        "params": params,
        "ema_params": ema_params,
        "opt_state": opt_state,
        "rng": rng,
    }
    _atomic_write_bytes(state_path, serialization.to_bytes(state_tree))

    meta: dict[str, Any] = {
        "epoch": int(epoch),
        "global_update": int(global_update),
        "best_metric": float(best_metric),
    }
    if extra is not None:
        meta.update(extra)
    _atomic_write_json(state_path.with_suffix(".json"), meta)


def load_train_state(
    path: str | os.PathLike[str],
    params_template: PyTree,
    ema_params_template: PyTree,
    opt_state_template: Any,
    rng_template: PRNGKeyArray,
) -> tuple[PyTree, PyTree, Any, PRNGKeyArray, dict[str, Any]]:
    """Restore full resumable training state saved by :func:`save_train_state`."""
    state_path = Path(path)
    template = {
        "params": params_template,
        "ema_params": ema_params_template,
        "opt_state": opt_state_template,
        "rng": rng_template,
    }
    with open(state_path, "rb") as f:
        restored = serialization.from_bytes(template, f.read())
    with open(state_path.with_suffix(".json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    return (
        restored["params"],
        restored["ema_params"],
        restored["opt_state"],
        restored["rng"],
        dict(meta),
    )
