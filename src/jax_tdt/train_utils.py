"""Shared training utilities for JAX/Optax scripts (EMA, XLA cache, logging)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int, PyTree

from jax_tdt.librispeech import (
    LibriSpeechRecord,
    download_librispeech_split,
    parse_librispeech_split,
)


def count_parameters(params: PyTree) -> int:
    """Count total scalar parameters in a JAX PyTree."""
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


def configure_jax(
    xla_cache_dir: str | None = None,
    matmul_precision: str = "default",
) -> None:
    """Configure persistent XLA compilation cache and default matmul precision."""
    if xla_cache_dir:
        cache_path = Path(xla_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update(
            "jax_compilation_cache_dir", str(cache_path.resolve())
        )
    if matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", matmul_precision)


def update_ema(
    ema_params: PyTree,
    params: PyTree,
    step: Int[Array, ""],
    ema_decay: float,
) -> PyTree:
    """Apply warmup-ramped exponential moving average update to parameters."""
    step_f = step.astype(jnp.float32)
    eff_decay = jnp.minimum(ema_decay, (1.0 + step_f) / (10.0 + step_f))
    return jax.tree_util.tree_map(
        lambda e, p: eff_decay * e + (1.0 - eff_decay) * p,
        ema_params,
        params,
    )


def append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    """Append one JSON record to a JSONL file, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(entry)) + "\n")


def load_librispeech_splits(
    splits: Sequence[str],
    data_dir: str | Path,
    max_duration_sec: float | None = 16.7,
) -> list[LibriSpeechRecord]:
    """Load LibriSpeech split names or local directory paths into records."""
    records: list[LibriSpeechRecord] = []
    for sp in splits:
        sp_dir = (
            Path(sp)
            if Path(sp).is_dir()
            else download_librispeech_split(sp, data_dir)
        )
        records.extend(
            parse_librispeech_split(sp_dir, max_duration_sec=max_duration_sec)
        )
    return records
