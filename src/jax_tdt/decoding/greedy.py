"""On-device jax.lax.while_loop + vmap TDT greedy decoder."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import cast

import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Bool, Float, Int, PyTree
import typeguard

from jax_tdt import model as tdt_model
from jax_tdt.decoding import step

_NEG_INF = -jnp.inf


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _GreedyCarry:
    """Loop state carried across jax.lax.while_loop in greedy TDT decoding."""

    t: Int[Array, ""]
    symbols_at_frame: Int[Array, ""]
    pred_vec: Float[Array, "pred_dim"]
    pred_state: PyTree
    tokens: Int[Array, "max_len"]
    out_len: Int[Array, ""]
    score: Float[Array, ""]
    num_steps: Int[Array, ""]
    dur_counts: Int[Array, "num_durations"]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GreedyOutput:
    """On-device greedy decode output (single utterance or vmap-batched)."""

    tokens: Int[Array, "*batch max_len"]
    lengths: Int[Array, "*batch"]
    scores: Float[Array, "*batch"]
    num_steps: Int[Array, "*batch"]
    dur_counts: Int[Array, "*batch num_durations"]


def make_jit_greedy_decoder(
    model: tdt_model.TDTModel,
    params: PyTree,
    *,
    max_symbols_per_step: int = 10,
    max_output_len: int = 512,
) -> Callable[
    [Float[Array, "batch time enc_dim"], Int[Array, "batch"]], GreedyOutput
]:
    """Build a vmap-batched, on-device jax.lax.while_loop TDT greedy decoder."""
    raw = step.make_raw_step_fns(model, params)
    blank_id = model.blank_id
    dur_arr: Int[Array, "num_durations"] = jnp.asarray(
        model.durations, dtype=jnp.int32
    )
    pos_mask: Bool[Array, "num_durations"] = dur_arr > 0
    num_durs = len(model.durations)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def _decode_one(
        enc_out: Float[Array, "time enc_dim"],
        enc_len: Int[Array, ""],
    ) -> GreedyOutput:
        init_vec, init_state = raw.init_pred_state()
        init_carry = _GreedyCarry(
            t=jnp.int32(0),
            symbols_at_frame=jnp.int32(0),
            pred_vec=init_vec,
            pred_state=init_state,
            tokens=jnp.full((max_output_len,), blank_id, dtype=jnp.int32),
            out_len=jnp.int32(0),
            score=jnp.float32(0.0),
            num_steps=jnp.int32(0),
            dur_counts=jnp.zeros((num_durs,), dtype=jnp.int32),
        )

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def cond_fn(carry: _GreedyCarry) -> Bool[Array, ""]:
            return carry.t < enc_len

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def body_fn(carry: _GreedyCarry) -> _GreedyCarry:
            tok_lp_b, dur_lp_b = raw.join_log_probs(
                enc_out[carry.t], carry.pred_vec[None, :]
            )
            tok_lp, dur_lp = tok_lp_b[0], dur_lp_b[0]

            tok_id = jnp.argmax(tok_lp).astype(jnp.int32)
            is_blank = tok_id == blank_id

            best_pos_k = jnp.argmax(
                jnp.where(pos_mask, dur_lp, _NEG_INF)
            ).astype(jnp.int32)
            best_any_k = jnp.argmax(dur_lp).astype(jnp.int32)
            chosen_k = jnp.where(is_blank, best_pos_k, best_any_k)
            dur = dur_arr[chosen_k]

            new_pvec, new_pstate = jax.lax.cond(
                is_blank,
                lambda _: (carry.pred_vec, carry.pred_state),
                lambda _: raw.pred_step(tok_id, carry.pred_state),
                operand=None,
            )

            write_pos = jnp.minimum(carry.out_len, max_output_len - 1)
            new_tokens = jnp.where(
                (~is_blank) & (carry.out_len < max_output_len),
                carry.tokens.at[write_pos].set(tok_id),
                carry.tokens,
            )
            new_out_len = jnp.where(
                is_blank,
                carry.out_len,
                jnp.minimum(carry.out_len + jnp.int32(1), max_output_len),
            )

            is_d0 = (~is_blank) & (dur == 0)
            hit_cap = is_d0 & (
                (carry.symbols_at_frame + 1) >= max_symbols_per_step
            )
            stay = is_d0 & (~hit_cap)
            new_t = jnp.where(
                stay,
                carry.t,
                jnp.where(hit_cap, carry.t + jnp.int32(1), carry.t + dur),
            )
            new_sym = jnp.where(
                stay, carry.symbols_at_frame + jnp.int32(1), jnp.int32(0)
            )

            return _GreedyCarry(
                t=new_t,
                symbols_at_frame=new_sym,
                pred_vec=new_pvec,
                pred_state=new_pstate,
                tokens=new_tokens,
                out_len=new_out_len,
                score=carry.score + tok_lp[tok_id] + dur_lp[chosen_k],
                num_steps=carry.num_steps + jnp.int32(1),
                dur_counts=carry.dur_counts.at[chosen_k].add(1),
            )

        final = jax.lax.while_loop(cond_fn, body_fn, init_carry)
        return GreedyOutput(
            tokens=final.tokens,
            lengths=final.out_len,
            scores=final.score,
            num_steps=final.num_steps,
            dur_counts=final.dur_counts,
        )

    compiled = jax.jit(jax.vmap(_decode_one, in_axes=(0, 0)))

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def decode_batch(
        enc_out: Float[Array, "batch time enc_dim"],
        enc_lens: Int[Array, "batch"],
    ) -> GreedyOutput:
        return cast(GreedyOutput, compiled(enc_out, enc_lens))

    return decode_batch
