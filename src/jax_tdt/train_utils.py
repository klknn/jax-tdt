"""Shared training utilities for JAX/Optax runners (EMA, XLA cache, splits)."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int, PyTree

from jax_tdt import librispeech


def count_parameters(params: PyTree) -> int:
    """Count total scalar parameters in a JAX PyTree."""
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


def configure_jax(
    xla_cache_dir: str | None = None,
    matmul_precision: str = "default",
) -> None:
    """Configure persistent XLA compilation cache and default matmul precision."""
    if xla_cache_dir:
        cache_path = pathlib.Path(xla_cache_dir)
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


def load_librispeech_splits(
    splits: Sequence[str],
    data_dir: str | pathlib.Path,
    max_duration_sec: float | None = 16.7,
) -> list[librispeech.LibriSpeechRecord]:
    """Load LibriSpeech split names or local directory paths into records."""
    records: list[librispeech.LibriSpeechRecord] = []
    for sp in splits:
        sp_dir = (
            pathlib.Path(sp)
            if pathlib.Path(sp).is_dir()
            else librispeech.download_librispeech_split(sp, data_dir)
        )
        records.extend(
            librispeech.parse_librispeech_split(
                sp_dir, max_duration_sec=max_duration_sec
            )
        )
    return records
