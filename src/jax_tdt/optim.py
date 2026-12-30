"""Step-based learning rate schedules and frontier optimizers (AdamW, RMSPropW, Muon, AdEMAMix, Lion)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree
import optax

_MUON_EXCLUDED_KEYS = frozenset(
    {"token_embed", "token_head", "duration_head", "codebook_head"}
)
_WD_EXCLUDED_KEYS = frozenset({"token_embed"})


@dataclass(frozen=True)
class OptimConfig:
    """Portable, step-based optimizer and LR schedule configuration."""

    optimizer: str = "adamw"
    lr_schedule: str = "cosine"
    lr: float = 1.5e-3
    init_lr: float = 1e-6
    end_lr: float = 1e-5
    warmup_steps: int | None = None
    warmup_ratio: float = 0.08
    decay_steps: int | None = None
    decay_ratio: float = 0.20
    wsd_decay: str = "cosine"
    weight_decay: float = 1e-2
    wd_mask_2d: bool = True
    grad_clip: float = 5.0
    b1: float = 0.9
    b2: float = 0.98
    eps: float = 1e-8
    momentum: float = 0.0
    nesterov: bool = False
    muon_beta: float = 0.95
    muon_consistent_rms: float = 0.2
    adam_lr_ratio: float = 1.0


def _path_keys(path: tuple[Any, ...]) -> tuple[str, ...]:
    keys: list[str] = []
    for entry in path:
        if hasattr(entry, "key"):
            keys.append(str(entry.key))
        elif hasattr(entry, "name"):
            keys.append(str(entry.name))
        else:
            keys.append(str(entry))
    return tuple(keys)


def make_weight_decay_mask(params: PyTree) -> PyTree:
    """Apply weight decay only to >=2D non-embedding kernels (excludes biases, norms, embeddings)."""

    def _mask_leaf(path: tuple[Any, ...], x: Array) -> bool:
        keys = _path_keys(path)
        if any(k in _WD_EXCLUDED_KEYS for k in keys):
            return False
        return x.ndim >= 2

    return jax.tree_util.tree_map_with_path(_mask_leaf, params)


def make_muon_dimension_numbers(params: PyTree) -> PyTree:
    """Route hidden 2D (and scanned 3D) linear kernels to Muon; embeddings/heads/1D/convs to AdamW."""

    def _dim_leaf(
        path: tuple[Any, ...], x: Array
    ) -> optax.contrib.MuonDimensionNumbers | None:
        keys = _path_keys(path)
        if any(k in _MUON_EXCLUDED_KEYS for k in keys):
            return None
        if x.ndim == 2:
            return optax.contrib.MuonDimensionNumbers(
                reduction_axis=(0,), output_axis=(1,)
            )
        if (
            x.ndim == 3
            and "blocks" in keys
            and "kernel" in keys
            and x.shape[1] > 1
            and x.shape[2] > 1
        ):
            return optax.contrib.MuonDimensionNumbers(
                reduction_axis=(1,), output_axis=(2,)
            )
        return None

    return jax.tree_util.tree_map_with_path(_dim_leaf, params)


def resolve_schedule_steps(
    config: OptimConfig,
    total_updates: int,
) -> tuple[int, int]:
    """Resolve concrete `(warmup_steps, decay_steps)` from step overrides or ratios."""
    total = max(1, int(total_updates))
    warmup = (
        max(1, int(config.warmup_steps))
        if config.warmup_steps is not None
        else max(1, int(total * config.warmup_ratio))
    )
    decay = (
        max(1, int(config.decay_steps))
        if config.decay_steps is not None
        else max(1, int(total * config.decay_ratio))
    )
    return warmup, decay


def build_lr_schedule(
    config: OptimConfig, total_updates: int
) -> optax.Schedule:
    """Build a step-based learning rate schedule (`cosine`, `wsd`, or `inv_sqrt`)."""
    total = max(1, int(total_updates))
    warmup, decay = resolve_schedule_steps(config, total)

    if config.lr_schedule == "cosine":
        return optax.warmup_cosine_decay_schedule(
            init_value=config.init_lr,
            peak_value=config.lr,
            warmup_steps=warmup,
            decay_steps=max(total, warmup + 1),
            end_value=config.end_lr,
        )

    if config.lr_schedule == "wsd":
        warmup_eff = min(warmup, max(1, total - 1))
        stable_end = max(warmup_eff, total - decay)
        decay_eff = max(1, total - stable_end)
        warmup_fn = optax.linear_schedule(
            init_value=config.init_lr,
            end_value=config.lr,
            transition_steps=warmup_eff,
        )
        stable_fn = optax.constant_schedule(config.lr)
        if config.wsd_decay == "cosine":
            alpha = config.end_lr / max(config.lr, 1e-12)
            decay_fn: optax.Schedule = optax.cosine_decay_schedule(
                init_value=config.lr, decay_steps=decay_eff, alpha=alpha
            )
        elif config.wsd_decay == "linear":
            decay_fn = optax.linear_schedule(
                init_value=config.lr,
                end_value=config.end_lr,
                transition_steps=decay_eff,
            )
        elif config.wsd_decay == "sqrt":
            lr_f = float(config.lr)
            end_f = float(config.end_lr)
            dec_f = float(decay_eff)

            def _sqrt_cooldown(count: Any) -> Array:
                frac = jnp.clip(
                    jnp.asarray(count, dtype=jnp.float32) / dec_f, 0.0, 1.0
                )
                return jnp.asarray(end_f, dtype=jnp.float32) + (
                    lr_f - end_f
                ) * (1.0 - jnp.sqrt(frac))

            decay_fn = _sqrt_cooldown
        else:
            raise ValueError(
                f"Unknown wsd_decay {config.wsd_decay!r}; expected 'cosine', 'linear', or 'sqrt'"
            )
        return optax.join_schedules(
            schedules=[warmup_fn, stable_fn, decay_fn],
            boundaries=[warmup_eff, stable_end],
        )

    if config.lr_schedule == "inv_sqrt":
        init_f = float(config.init_lr)
        lr_f = float(config.lr)
        end_f = float(config.end_lr)
        wu_f = float(warmup)

        def _inv_sqrt(count: Any) -> Array:
            step = jnp.asarray(count, dtype=jnp.float32)
            warm_lr = init_f + (lr_f - init_f) * jnp.clip(step / wu_f, 0.0, 1.0)
            dec_lr = jnp.maximum(
                end_f, lr_f * jnp.sqrt(wu_f / jnp.maximum(step, wu_f))
            )
            return jnp.where(step < wu_f, warm_lr, dec_lr)

        return _inv_sqrt

    raise ValueError(
        f"Unknown lr_schedule {config.lr_schedule!r}; expected 'cosine', 'wsd', or 'inv_sqrt'"
    )


def build_optimizer(
    config: OptimConfig,
    total_updates: int,
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Build an Optax optimizer chain and its step-based LR schedule."""
    schedule = build_lr_schedule(config, total_updates)
    wd_mask: Callable[[PyTree], PyTree] | None = (
        make_weight_decay_mask if config.wd_mask_2d else None
    )

    if config.optimizer == "adamw":
        base_opt: optax.GradientTransformation = optax.adamw(
            learning_rate=schedule,
            b1=config.b1,
            b2=config.b2,
            eps=config.eps,
            weight_decay=config.weight_decay,
            mask=wd_mask,
            nesterov=config.nesterov,
        )
    elif config.optimizer == "rmspropw":
        # Modern RMSPropW: bias-corrected RMS scaling (eps outside sqrt) + optional normalized
        # EMA momentum (LaPropW, 1:1 LR scale) + decoupled weight decay.
        chain_steps: list[optax.GradientTransformation] = [
            optax.scale_by_rms(
                decay=config.b2,
                eps=config.eps,
                eps_in_sqrt=False,
                bias_correction=True,
            ),
        ]
        if config.momentum > 0.0:
            chain_steps.append(optax.ema(decay=config.momentum, debias=True))
        if config.weight_decay > 0.0:
            chain_steps.append(
                optax.add_decayed_weights(config.weight_decay, mask=wd_mask)
            )
        chain_steps.append(optax.scale_by_learning_rate(schedule))
        base_opt = optax.chain(*chain_steps)
    elif config.optimizer == "muon":
        adam_sched: optax.Schedule = (
            schedule
            if config.adam_lr_ratio == 1.0
            else (
                lambda count: (
                    jnp.asarray(schedule(count)) * float(config.adam_lr_ratio)
                )
            )
        )
        base_opt = optax.contrib.muon(
            learning_rate=schedule,
            beta=config.muon_beta,
            eps=config.eps,
            weight_decay=config.weight_decay,
            weight_decay_mask=wd_mask,
            nesterov=True,
            adam_b1=config.b1,
            adam_b2=config.b2,
            adam_weight_decay=0.0 if config.wd_mask_2d else config.weight_decay,
            adam_learning_rate=adam_sched,
            muon_weight_dimension_numbers=make_muon_dimension_numbers,
            consistent_rms=config.muon_consistent_rms,
        )
    elif config.optimizer == "ademamix":
        base_opt = optax.contrib.ademamix(
            learning_rate=schedule,
            b1=config.b1,
            b2=config.b2,
            b3=0.999,
            alpha=5.0,
            eps=config.eps,
            weight_decay=config.weight_decay,
            mask=wd_mask,
        )
    elif config.optimizer == "lion":
        base_opt = optax.lion(
            learning_rate=schedule,
            b1=config.b1,
            b2=config.b2,
            weight_decay=config.weight_decay,
            mask=wd_mask,
        )
    else:
        raise ValueError(
            f"Unknown optimizer {config.optimizer!r}; "
            "expected 'adamw', 'rmspropw', 'muon', 'ademamix', or 'lion'"
        )

    if config.grad_clip > 0.0:
        return optax.chain(
            optax.clip_by_global_norm(config.grad_clip), base_opt
        ), schedule
    return base_opt, schedule
