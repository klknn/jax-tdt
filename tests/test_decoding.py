"""Tests for TDT greedy and beam search decoding."""

from __future__ import annotations

from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
import numpy as np
import pytest

from jax_tdt.decoding import (
    TDTDecodeFns,
    decode_dataset,
    make_decode_fns,
    make_jit_beam_decoder,
    make_jit_greedy_decoder,
    tdt_beam_search,
    tdt_greedy_decode,
)
from jax_tdt.encoder import build_conformer_encoder, build_transformer_encoder
from jax_tdt.joiner import TDTJoiner
from jax_tdt.loss import tdt_loss
from jax_tdt.model import TDTModel
from jax_tdt.predictor import (
    LocalTransformerPredictionNetwork,
    LSTMPredictionNetwork,
    build_stateless_predictor,
    build_v2_embed_predictor,
)
from jax_tdt.protocols import PredictionNetwork


@pytest.mark.parametrize("hat", [False, True])
def test_beam_search_matches_exact_tdt_marginal_probability(hat: bool) -> None:
    """With unbounded beam size, TDT beam search score equals -tdt_loss for any sequence."""
    model = TDTModel(
        encoder=build_transformer_encoder(
            d_model=16, num_heads=2, num_layers=1, d_ff=32, conv_channels=8
        ),
        predictor=build_stateless_predictor(
            vocab_size=4, embed_dim=8, context_size=2
        ),
        joiner=TDTJoiner(vocab_size=4, num_durations=3, joint_dim=16),
        durations=(0, 1, 2),
        hat=hat,
    )
    rng = jax.random.PRNGKey(7)
    feats = jax.random.normal(
        rng, (1, 12, 16), dtype=jnp.float32
    )  # subsampled T = 3
    feat_lens = jnp.array([12], dtype=jnp.int32)
    dummy_targets = jnp.array([[1, 2]], dtype=jnp.int32)

    params = model.init(
        rng, feats, feat_lens, dummy_targets, deterministic=True
    )["params"]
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
        top_k_tokens=model.vocab_size,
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
            jnp.tile(jnp.array([-10.0, -10.0, 10.0, -10.0, -10.0]), (b, 1)),
            axis=-1,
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
            jnp.tile(jnp.array([10.0, -10.0, -10.0, -10.0, -10.0]), (b, 1)),
            axis=-1,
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


@pytest.mark.parametrize(
    "predictor_type", ["stateless", "v2_embed", "lstm", "local_transformer"]
)
@pytest.mark.parametrize("hat", [False, True])
def test_jit_greedy_and_beam_match_python_reference(
    predictor_type: str, hat: bool
) -> None:
    """On-device while_loop greedy and lax.scan beam decoders match Python references across predictors."""
    vocab_size = 6
    if predictor_type == "stateless":
        pred: PredictionNetwork = build_stateless_predictor(
            vocab_size=vocab_size, embed_dim=8, context_size=2
        )
    elif predictor_type == "v2_embed":
        pred = build_v2_embed_predictor(
            vocab_size=vocab_size,
            embed_dim=8,
            hidden_dim=16,
            context_size=2,
            num_heads=2,
        )
    elif predictor_type == "lstm":
        pred = LSTMPredictionNetwork(
            vocab_size=vocab_size, embed_dim=8, hidden_dim=16, num_layers=1
        )
    else:
        pred = LocalTransformerPredictionNetwork(
            vocab_size=vocab_size,
            embed_dim=8,
            hidden_dim=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            left_context=3,
        )
    model = TDTModel(
        encoder=build_conformer_encoder(
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            conv_channels=8,
            conv_kernel_size=3,
            subsampling_factor=4,
            causal=True,
            left_context=4,
        ),
        predictor=pred,
        joiner=TDTJoiner(vocab_size=vocab_size, num_durations=3, joint_dim=16),
        durations=(0, 1, 2),
        hat=hat,
    )
    rng = jax.random.PRNGKey(19)
    # Batch of 3 with varied lengths including an empty utterance (enc_len == 0)
    feats = jax.random.normal(rng, (3, 16, 16), dtype=jnp.float32)
    feat_lens = jnp.array([16, 12, 0], dtype=jnp.int32)
    dummy_targets = jnp.array([[1, 2], [3, 4], [1, 0]], dtype=jnp.int32)

    params = model.init(
        rng, feats, feat_lens, dummy_targets, deterministic=True
    )["params"]
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        cast(nn.Module, model.encoder).apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )
    # Explicitly test enc_len == 0 on last batch item
    enc_lens = enc_lens.at[2].set(0)

    decode_fns = make_decode_fns(model, params)
    jit_greedy = make_jit_greedy_decoder(
        model, params, max_symbols_per_step=5, max_output_len=64
    )
    jit_beam = make_jit_beam_decoder(
        model,
        params,
        beam_size=64,
        max_symbols_per_step=2,
        top_k_tokens=vocab_size,
        max_output_len=16,
    )

    g_out = jit_greedy(enc_out, enc_lens)
    b_out = jit_beam(enc_out, enc_lens)

    for i in range(3):
        t_len = int(enc_lens[i])
        ref_g = tdt_greedy_decode(
            enc_out[i],
            t_len,
            decode_fns,
            durations=model.durations,
            blank_id=model.blank_id,
            max_symbols_per_step=5,
        )
        got_g_tokens = tuple(
            int(x) for x in np.asarray(g_out.tokens[i, : int(g_out.lengths[i])])
        )
        assert got_g_tokens == ref_g.tokens
        assert int(g_out.num_steps[i]) == ref_g.num_steps
        np.testing.assert_allclose(
            float(g_out.scores[i]), ref_g.score, rtol=1e-4, atol=1e-4
        )
        for k, d in enumerate(model.durations):
            assert int(g_out.dur_counts[i, k]) == ref_g.duration_counts[d]

        ref_b = tdt_beam_search(
            enc_out[i],
            t_len,
            decode_fns,
            durations=model.durations,
            blank_id=model.blank_id,
            beam_size=64,
            max_symbols_per_step=2,
            top_k_tokens=vocab_size,
        )
        got_b_tokens = tuple(
            int(x)
            for x in np.asarray(b_out.tokens[i, 0, : int(b_out.lengths[i, 0])])
        )
        assert got_b_tokens == ref_b[0].tokens
        np.testing.assert_allclose(
            float(b_out.scores[i, 0]), ref_b[0].score, rtol=1e-4, atol=1e-4
        )


def test_decode_dataset_greedy_and_beam() -> None:
    """Verify decode_dataset returns well-formed predictions and stats for greedy and beam modes."""
    model = TDTModel(
        encoder=build_conformer_encoder(
            d_model=16,
            num_heads=2,
            num_layers=2,
            d_ff=32,
            conv_channels=8,
            conv_kernel_size=3,
            scan_layers=True,
            remat=True,
        ),
        predictor=build_stateless_predictor(
            vocab_size=8, embed_dim=8, context_size=2
        ),
        joiner=TDTJoiner(vocab_size=8, num_durations=3, joint_dim=16),
        durations=(0, 1, 2),
        hat=True,
    )
    rng = jax.random.PRNGKey(29)
    feats_list = [
        np.asarray(
            jax.random.normal(
                jax.random.PRNGKey(i), (16 + 4 * i, 16), dtype=jnp.float32
            )
        )
        for i in range(4)
    ]
    params = model.init(
        rng,
        jnp.zeros((1, 16, 16), dtype=jnp.float32),
        jnp.array([16], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.int32),
        deterministic=True,
    )["params"]

    g_preds, g_stats = decode_dataset(
        model, params, feats_list, mode="greedy", encode_batch_size=2
    )
    b_preds, b_stats = decode_dataset(
        model,
        params,
        feats_list,
        mode="beam",
        beam_size=4,
        max_symbols_per_step=3,
        length_penalty=0.5,
        encode_batch_size=2,
    )
    assert len(g_preds) == 4
    assert len(b_preds) == 4
    assert g_stats["enc_frames"] > 0
    assert g_stats["decode_steps"] > 0
    assert g_stats["frames_per_step"] > 0
    assert b_stats["enc_frames"] == g_stats["enc_frames"]
