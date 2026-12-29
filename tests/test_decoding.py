"""Tests for TDT greedy and beam search decoding."""

from __future__ import annotations

from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_tdt.decoding import (
    TDTDecodeFns,
    make_decode_fns,
    tdt_beam_search,
    tdt_greedy_decode,
)
from jax_tdt.loss import tdt_loss
from jax_tdt.model import TDTConfig, build_tdt_model
from jax_tdt.types import PyTree


@pytest.mark.parametrize("hat", [False, True])
def test_beam_search_matches_exact_tdt_marginal_probability(hat: bool) -> None:
    """With unbounded beam size, TDT beam search score equals -tdt_loss for any sequence."""
    cfg = TDTConfig(
        vocab_size=4,
        blank_id=0,
        durations=(0, 1, 2),
        d_model=16,
        num_heads=2,
        num_layers=1,
        d_ff=32,
        conv_channels=8,
        pred_embed_dim=8,
        pred_context_size=2,
        joint_dim=16,
        hat=hat,
    )
    model = build_tdt_model(cfg)
    rng = jax.random.PRNGKey(7)
    feats = jax.random.normal(rng, (1, 12, 16), dtype=jnp.float32)  # subsampled T = 3
    feat_lens = jnp.array([12], dtype=jnp.int32)
    dummy_targets = jnp.array([[1, 2]], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, dummy_targets, deterministic=True)["params"]
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        cast(nn.Module, model.encoder).apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )
    enc_len = int(enc_lens[0])
    assert enc_len == 3

    decode_fns = make_decode_fns(model, params)
    hyps = tdt_beam_search(
        enc_out[0],
        enc_len,
        decode_fns,
        durations=model.durations,
        blank_id=model.blank_id,
        beam_size=64,
        max_symbols_per_step=4,
        top_k_tokens=cfg.vocab_size,
    )

    best = hyps[0]
    if len(best.tokens) > 0:
        tgt = jnp.asarray([list(best.tokens)], dtype=jnp.int32)
        tgt_len = jnp.array([len(best.tokens)], dtype=jnp.int32)
    else:
        tgt = jnp.zeros((1, 1), dtype=jnp.int32)
        tgt_len = jnp.array([0], dtype=jnp.int32)

    tok_l, dur_l, _ = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, tgt, deterministic=True
        ),
    )
    exact_nll = float(
        tdt_loss(
            tok_l,
            dur_l,
            tgt,
            enc_lens,
            tgt_len,
            durations=model.durations,
            sigma=0.0,
            hat=model.hat,
        )[0]
    )
    np.testing.assert_allclose(best.score, -exact_nll, rtol=1e-2, atol=1e-2)


def _dummy_decode_fns(
    join_fn,
) -> TDTDecodeFns:
    """Wrap a synthetic joiner callback with a trivial last-token predictor."""

    def init_pred_state() -> tuple[jax.Array, PyTree]:
        vec = jnp.array([0.0], dtype=jnp.float32)
        return vec, jnp.int32(0)

    def pred_step(token: jax.Array, state: PyTree) -> tuple[jax.Array, PyTree]:
        del state
        return jnp.array([token.astype(jnp.float32)]), token

    return TDTDecodeFns(
        init_pred_state=init_pred_state,
        pred_step=pred_step,
        join_log_probs=join_fn,
    )


def test_greedy_decode_frame_skipping_and_d0_guard() -> None:
    """Verify greedy TDT decoder skips multiple frames and guards infinite d=0 loops."""
    durations = (0, 1, 2, 3, 4)

    def skip2_join(
        enc_frame: jax.Array, pred_vecs: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del enc_frame
        b = pred_vecs.shape[0]
        tok_lp = jax.nn.log_softmax(
            jnp.tile(jnp.array([-10.0, -10.0, 10.0, -10.0]), (b, 1)), axis=-1
        )
        dur_lp = jax.nn.log_softmax(
            jnp.tile(jnp.array([-10.0, -10.0, 10.0, -10.0, -10.0]), (b, 1)), axis=-1
        )
        return tok_lp, dur_lp

    res = tdt_greedy_decode(
        jnp.zeros((6, 4), dtype=jnp.float32),
        enc_len=6,
        decode_fns=_dummy_decode_fns(skip2_join),
        durations=durations,
        blank_id=0,
    )
    assert res.tokens == (2, 2, 2)
    assert res.num_steps == 3
    assert res.duration_counts[2] == 3

    def d0_join(
        enc_frame: jax.Array, pred_vecs: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del enc_frame
        b = pred_vecs.shape[0]
        tok_lp = jax.nn.log_softmax(
            jnp.tile(jnp.array([-10.0, 10.0, -10.0]), (b, 1)), axis=-1
        )
        dur_lp = jax.nn.log_softmax(
            jnp.tile(jnp.array([10.0, -10.0, -10.0, -10.0, -10.0]), (b, 1)), axis=-1
        )
        return tok_lp, dur_lp

    res2 = tdt_greedy_decode(
        jnp.zeros((2, 4), dtype=jnp.float32),
        enc_len=2,
        decode_fns=_dummy_decode_fns(d0_join),
        durations=durations,
        blank_id=0,
        max_symbols_per_step=3,
    )
    assert res2.tokens == (1,) * 6
    assert res2.num_steps == 6


def test_beam_search_prefix_merging_beats_single_path() -> None:
    """Two duration paths yielding token (1,) sum via logaddexp to beat token (2,)."""
    durations = (0, 1, 2)

    def synthetic_join(
        enc_frame: jax.Array, pred_vecs: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        t_val = int(enc_frame[0])
        b = pred_vecs.shape[0]
        tok_list = []
        dur_list = []
        for i in range(b):
            last_tok = int(pred_vecs[i, 0])
            if t_val == 0 and last_tok == 0:
                tok_probs = jnp.array([0.05, 0.45, 0.50])
                dur_probs = jnp.array([0.01, 0.49, 0.50])
            elif t_val == 1 and last_tok == 1:
                tok_probs = jnp.array([0.98, 0.01, 0.01])
                dur_probs = jnp.array([0.01, 0.98, 0.01])
            elif t_val == 1 and last_tok == 2:
                tok_probs = jnp.array([0.02, 0.49, 0.49])
                dur_probs = jnp.array([0.01, 0.98, 0.01])
            else:
                tok_probs = jnp.array([0.98, 0.01, 0.01])
                dur_probs = jnp.array([0.01, 0.98, 0.01])
            tok_list.append(jnp.log(tok_probs))
            dur_list.append(jnp.log(dur_probs))
        return jnp.stack(tok_list, axis=0), jnp.stack(dur_list, axis=0)

    enc = jnp.array([[0.0], [1.0]], dtype=jnp.float32)
    hyps = tdt_beam_search(
        enc,
        enc_len=2,
        decode_fns=_dummy_decode_fns(synthetic_join),
        durations=durations,
        blank_id=0,
        beam_size=4,
        max_symbols_per_step=2,
    )
    assert hyps[0].tokens == (1,)
