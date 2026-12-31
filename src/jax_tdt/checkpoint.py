"""Atomic msgpack weight and training-state serialization (zero JSON configs)."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import flax.serialization as serialization
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray, PyTree


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, path)


def save_params(path: str | os.PathLike[str], params: PyTree) -> None:
    """Atomically serialize a parameter PyTree to a `.msgpack` file."""
    _atomic_write_bytes(pathlib.Path(path), serialization.to_bytes(params))


def load_params(
    path: str | os.PathLike[str],
    params_template: PyTree,
) -> PyTree:
    """Deserialize a `.msgpack` parameter PyTree matching `params_template`."""
    with open(path, "rb") as f:
        return serialization.from_bytes(params_template, f.read())


def save_train_state(
    path: str | os.PathLike[str],
    params: PyTree,
    ema_params: PyTree,
    opt_state: Any,
    rng: PRNGKeyArray,
    epoch: int,
    global_update: int,
    best_metric: float,
) -> None:
    """Atomically save full resumable training state into a single `.msgpack`."""
    state_tree = {
        "params": params,
        "ema_params": ema_params,
        "opt_state": opt_state,
        "rng": rng,
        "epoch": jnp.int32(epoch),
        "global_update": jnp.int32(global_update),
        "best_metric": jnp.float32(best_metric),
    }
    _atomic_write_bytes(pathlib.Path(path), serialization.to_bytes(state_tree))


def load_train_state(
    path: str | os.PathLike[str],
    params_template: PyTree,
    ema_params_template: PyTree,
    opt_state_template: Any,
    rng_template: PRNGKeyArray,
) -> tuple[PyTree, PyTree, Any, PRNGKeyArray, int, int, float]:
    """Restore full resumable training state saved by `save_train_state`."""
    template = {
        "params": params_template,
        "ema_params": ema_params_template,
        "opt_state": opt_state_template,
        "rng": rng_template,
        "epoch": jnp.int32(0),
        "global_update": jnp.int32(0),
        "best_metric": jnp.float32(0.0),
    }
    with open(path, "rb") as f:
        restored = serialization.from_bytes(template, f.read())
    return (
        restored["params"],
        restored["ema_params"],
        restored["opt_state"],
        restored["rng"],
        int(restored["epoch"]),
        int(restored["global_update"]),
        float(restored["best_metric"]),
    )
