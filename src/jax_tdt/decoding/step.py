"""Step callback bundle for protocol-agnostic TDT decoding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, Int, PyTree
import typeguard

from jax_tdt import loss
from jax_tdt import model as tdt_model


@dataclasses.dataclass(frozen=True)
class TDTDecodeFns:
    """Protocol-agnostic step callbacks used by greedy and beam TDT decoders."""

    init_pred_state: Callable[[], tuple[Float[Array, "pred_dim"], PyTree]]
    pred_step: Callable[
        [Int[Array, ""], PyTree],
        tuple[Float[Array, "pred_dim"], PyTree],
    ]
    join_log_probs: Callable[
        [Float[Array, "enc_dim"], Float[Array, "batch pred_dim"]],
        tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]],
    ]


def make_raw_step_fns(
    model: tdt_model.TDTModel, params: PyTree
) -> TDTDecodeFns:
    """Build pure single-step callbacks suitable for lax.scan / while_loop."""
    params_map = cast(Mapping[str, Any], params)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    pred_params = params_map["predictor"]
    join_params = params_map["joiner"]

    def _init_pred_state() -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, state_b = cast(
            tuple[Float[Array, "1 pred_dim"], PyTree],
            pred_mod.apply({"params": pred_params}, 1, method="init_state"),
        )
        return pred_vec_b[0], state_b

    def _pred_step(
        token: Int[Array, ""],
        state: PyTree,
    ) -> tuple[Float[Array, "pred_dim"], PyTree]:
        pred_vec_b, next_state_b = cast(
            tuple[Float[Array, "1 pred_dim"], PyTree],
            pred_mod.apply(
                {"params": pred_params},
                token[None],
                state,
                deterministic=True,
                method="step",
            ),
        )
        return pred_vec_b[0], next_state_b

    def _join_log_probs(
        enc_frame: Float[Array, "enc_dim"],
        pred_vecs: Float[Array, "batch pred_dim"],
    ) -> tuple[
        Float[Array, "batch vocab"], Float[Array, "batch num_durations"]
    ]:
        batch = pred_vecs.shape[0]
        enc_tiled = jnp.broadcast_to(
            enc_frame[None, :], (batch, enc_frame.shape[0])
        )
        tok_logits, dur_logits = cast(
            tuple[
                Float[Array, "batch vocab"],
                Float[Array, "batch num_durations"],
            ],
            join_mod.apply(
                {"params": join_params},
                enc_tiled,
                pred_vecs,
                method="join_step",
            ),
        )
        tok_lp = (
            loss.hat_token_log_probs(tok_logits, blank_id=model.blank_id)
            if model.hat
            else jax.nn.log_softmax(tok_logits.astype(jnp.float32), axis=-1)
        )
        dur_lp = jax.nn.log_softmax(dur_logits.astype(jnp.float32), axis=-1)
        return tok_lp, dur_lp

    return TDTDecodeFns(
        init_pred_state=_init_pred_state,
        pred_step=_pred_step,
        join_log_probs=_join_log_probs,
    )


def make_decode_fns(model: tdt_model.TDTModel, params: PyTree) -> TDTDecodeFns:
    """Build JIT-compiled step callbacks for Python-loop greedy/beam decoders."""
    raw = make_raw_step_fns(model, params)
    return TDTDecodeFns(
        init_pred_state=jax.jit(raw.init_pred_state),
        pred_step=jax.jit(
            jaxtyping.jaxtyped(typechecker=typeguard.typechecked)(raw.pred_step)
        ),
        join_log_probs=jax.jit(
            jaxtyping.jaxtyped(typechecker=typeguard.typechecked)(
                raw.join_log_probs
            )
        ),
    )
