"""Tests for Protocol abstractions, Flax Linen TDTModel, pygrain loader, and jaxtyping."""

from __future__ import annotations

from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, Int, PyTree
import numpy as np
import pytest
import typeguard

from jax_tdt import (
    data,
    encoder,
    features,
    joiner,
    layers,
    loss,
    predictor,
    protocols,
)
from jax_tdt import model as tdt_model
from jax_tdt.decoding import reference, step


def _tiny_model() -> tdt_model.TDTModel:
    return tdt_model.TDTModel(
        encoder=encoder.build_transformer_encoder(
            d_model=64,
            num_heads=4,
            num_layers=2,
            d_ff=128,
            conv_channels=32,
            dropout_rate=0.1,
        ),
        predictor=predictor.build_stateless_predictor(
            vocab_size=28, embed_dim=32, context_size=2
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=28, num_durations=5, joint_dim=64, dropout_rate=0.1
        ),
        durations=(0, 1, 2, 3, 4),
    )


def test_concrete_components_satisfy_protocols() -> None:
    enc = encoder.build_transformer_encoder(
        d_model=64, num_heads=4, num_layers=1
    )
    pred = predictor.build_stateless_predictor(
        vocab_size=28, embed_dim=32, context_size=2
    )
    jnr = joiner.TDTJoiner(vocab_size=28, num_durations=5)
    tok = data.CharTokenizer()
    fe = features.LogMelFeatureExtractor(features.FeatureConfig())
    wav_aug = features.SpeedPerturbAugment()
    id_wav_aug = features.IdentityWaveformAugment()
    spec_aug = features.SpecAugment()
    id_spec_aug = features.IdentityFeatureAugment()

    dummy_utts = [
        data.Utterance(
            utt_id=f"u{i}",
            speaker="s0",
            text="A B",
            feats=np.zeros((100, 80), dtype=np.float32),
            target_ids=np.array([2, 1, 3], dtype=np.int32),
        )
        for i in range(6)
    ]
    loader = data.GrainDataLoader(
        dummy_utts, batch_size=2, shuffle=True, drop_last=True
    )

    assert isinstance(enc, protocols.Encoder)
    assert isinstance(pred, protocols.PredictionNetwork)
    assert isinstance(jnr, protocols.Joiner)
    assert isinstance(tok, protocols.Tokenizer)
    assert isinstance(fe, protocols.FeatureExtractor)
    assert isinstance(wav_aug, protocols.WaveformAugment)
    assert isinstance(id_wav_aug, protocols.WaveformAugment)
    assert isinstance(spec_aug, protocols.FeatureAugment)
    assert isinstance(id_spec_aug, protocols.FeatureAugment)
    assert isinstance(loader, protocols.DataLoader)


def test_model_forward_shapes_and_stateless_predictor() -> None:
    model = _tiny_model()
    rng = jax.random.PRNGKey(0)

    feats = jnp.ones((2, 40, 80), dtype=jnp.float32)
    feat_lens = jnp.array([40, 28], dtype=jnp.int32)
    targets = jnp.array([[1, 2, 3, 4], [5, 6, 0, 0]], dtype=jnp.int32)

    variables = model.init(rng, feats, feat_lens, targets, deterministic=True)
    params = variables["params"]

    # Predictor must be strictly embedding-only (only token_embed parameter table)
    assert set(params["predictor"].keys()) == {"token_embed"}

    tok_logits, dur_logits, enc_lens = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params},
            feats,
            feat_lens,
            targets,
            deterministic=False,
            rngs={"dropout": jax.random.PRNGKey(1)},
        ),
    )

    assert tok_logits.shape == (2, 10, 5, model.vocab_size)
    assert dur_logits.shape == (2, 10, 5, len(model.durations))
    np.testing.assert_array_equal(np.asarray(enc_lens), np.array([10, 7]))


def test_step_methods_match_full_forward() -> None:
    model = _tiny_model()
    rng = jax.random.PRNGKey(42)

    feats = jax.random.normal(rng, (2, 32, 80), dtype=jnp.float32)
    feat_lens = jnp.array([32, 24], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12], [5, 1, 9]], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]
    tok_full, dur_full, _ = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, targets, deterministic=True
        ),
    )
    enc_mod = cast(nn.Module, model.encoder)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    enc_out, _ = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )

    # Walk predictor via protocol init_state / step and verify exact equivalence to full forward
    pred_vec, state = cast(
        tuple[jax.Array, PyTree],
        pred_mod.apply({"params": params["predictor"]}, 2, method="init_state"),
    )
    for u in range(targets.shape[1] + 1):
        for t in range(enc_out.shape[1]):
            tok_step, dur_step = cast(
                tuple[jax.Array, jax.Array],
                join_mod.apply(
                    {"params": params["joiner"]},
                    enc_out[:, t, :],
                    pred_vec,
                    method="join_step",
                ),
            )
            np.testing.assert_allclose(
                np.asarray(tok_step),
                np.asarray(tok_full[:, t, u, :]),
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(dur_step),
                np.asarray(dur_full[:, t, u, :]),
                rtol=1e-5,
                atol=1e-5,
            )
        if u < targets.shape[1]:
            pred_vec, state = cast(
                tuple[jax.Array, PyTree],
                pred_mod.apply(
                    {"params": params["predictor"]},
                    targets[:, u],
                    state,
                    deterministic=True,
                    method="step",
                ),
            )


def test_swappable_custom_protocol_components() -> None:
    """Verify custom encoder, stateful predictor, and joiner drop cleanly into TDTModel."""

    class LinearEncoder(nn.Module):
        enc_dim: int = 16

        @nn.compact
        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def __call__(
            self,
            feats: Float[Array, "batch time feat"],
            feat_lengths: Int[Array, "batch"],
            deterministic: bool = True,
        ) -> tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]]:
            del deterministic
            return nn.Dense(self.enc_dim)(feats), feat_lengths

    class RunningSumPredictor(nn.Module):
        """Stateful toy predictor accumulating token embeddings."""

        vocab_size: int = 8
        pred_dim: int = 12
        blank_id: int = 0

        def setup(self) -> None:
            self.emb = nn.Embed(self.vocab_size, self.pred_dim)

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def __call__(
            self,
            targets: Int[Array, "batch target"],
            deterministic: bool = True,
        ) -> Float[Array, "batch target_plus_1 pred_dim"]:
            del deterministic
            b = targets.shape[0]
            bos = jnp.full((b, 1), self.blank_id, dtype=targets.dtype)
            seq = jnp.concatenate([bos, targets], axis=1)
            return jnp.cumsum(self.emb(seq), axis=1)

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def init_state(
            self,
            batch_size: int,
        ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
            bos = jnp.full((batch_size,), self.blank_id, dtype=jnp.int32)
            h = self.emb(bos)
            return h, h

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def step(
            self,
            token: Int[Array, "batch"],
            state: PyTree,
            deterministic: bool = True,
        ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
            del deterministic
            prev_h: Float[Array, "batch pred_dim"] = state  # type: ignore[assignment]
            h = prev_h + self.emb(token)
            return h, h

    class ReluJoiner(nn.Module):
        vocab_size: int = 8
        num_durations: int = 3
        joint_dim: int = 16

        def setup(self) -> None:
            self.ep = nn.Dense(self.joint_dim)
            self.pp = nn.Dense(self.joint_dim)
            self.out = nn.Dense(self.vocab_size + self.num_durations)

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def __call__(
            self,
            enc_out: Float[Array, "batch time enc_dim"],
            pred_out: Float[Array, "batch target_plus_1 pred_dim"],
            deterministic: bool = True,
        ) -> tuple[
            Float[Array, "batch time target_plus_1 vocab"],
            Float[Array, "batch time target_plus_1 num_durations"],
        ]:
            del deterministic
            h = nn.relu(
                self.ep(enc_out)[:, :, None, :]
                + self.pp(pred_out)[:, None, :, :]
            )
            logits = self.out(h)
            return logits[..., : self.vocab_size], logits[
                ..., self.vocab_size :
            ]

        @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
        def join_step(
            self,
            enc_frame: Float[Array, "batch enc_dim"],
            pred_vec: Float[Array, "batch pred_dim"],
        ) -> tuple[
            Float[Array, "batch vocab"], Float[Array, "batch num_durations"]
        ]:
            h = nn.relu(self.ep(enc_frame) + self.pp(pred_vec))
            logits = self.out(h)
            return logits[..., : self.vocab_size], logits[
                ..., self.vocab_size :
            ]

    enc = LinearEncoder()
    pred = RunningSumPredictor()
    jnr = ReluJoiner()
    assert isinstance(enc, protocols.Encoder)
    assert isinstance(pred, protocols.PredictionNetwork)
    assert isinstance(jnr, protocols.Joiner)

    model = tdt_model.TDTModel(
        encoder=enc,
        predictor=pred,
        joiner=jnr,
        durations=(0, 1, 2),
        blank_id=0,
    )
    rng = jax.random.PRNGKey(123)
    feats = jax.random.normal(rng, (1, 4, 10), dtype=jnp.float32)
    lens = jnp.array([4], dtype=jnp.int32)
    targets = jnp.array([[2, 5]], dtype=jnp.int32)

    params = model.init(rng, feats, lens, targets, deterministic=True)["params"]
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc.apply(
            {"params": params["encoder"]}, feats, lens, deterministic=True
        ),
    )

    decode_fns = step.make_decode_fns(model, params)
    greedy = reference.tdt_greedy_decode(
        enc_out[0], int(enc_lens[0]), decode_fns, durations=(0, 1, 2)
    )
    beam = reference.tdt_beam_search(
        enc_out[0],
        int(enc_lens[0]),
        decode_fns,
        durations=(0, 1, 2),
        beam_size=4,
    )
    assert isinstance(greedy.tokens, tuple)
    assert len(beam) > 0


def test_grain_dataloader_buckets_and_epochs() -> None:
    utts = [
        data.Utterance(
            utt_id=f"u{i}",
            speaker="s0",
            text="YES",
            feats=np.ones((80 + i * 20, 80), dtype=np.float32),
            target_ids=np.array([26, 6, 20], dtype=np.int32),
        )
        for i in range(10)
    ]
    loader = data.GrainDataLoader(
        utts,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        seed=7,
        time_buckets=(256, 448),
        target_buckets=(16, 32),
    )
    assert len(loader) == 2
    batches_ep1 = list(loader)
    batches_ep2 = list(loader)
    assert len(batches_ep1) == 2
    assert len(batches_ep2) == 2
    assert batches_ep1[0].feats.shape == (4, 256, 80)
    assert batches_ep1[0].targets.shape == (4, 16)
    # Different epoch seeds should shuffle differently across epochs
    ids_ep1 = [b.utt_ids for b in batches_ep1]
    ids_ep2 = [b.utt_ids for b in batches_ep2]
    assert ids_ep1 != ids_ep2


def test_model_end_to_end_jit_grad() -> None:
    model = _tiny_model()
    rng = jax.random.PRNGKey(3)
    feats = jax.random.normal(rng, (2, 32, 80), dtype=jnp.float32)
    feat_lens = jnp.array([32, 24], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12], [5, 1, 0]], dtype=jnp.int32)
    tgt_lens = jnp.array([3, 2], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]

    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        tok_l, dur_l, enc_l = cast(
            tuple[jax.Array, jax.Array, jax.Array],
            model.apply(
                {"params": p},
                feats,
                feat_lens,
                targets,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(9)},
            ),
        )
        return jnp.mean(
            loss.tdt_loss(
                tok_l,
                dur_l,
                targets,
                enc_l,
                tgt_lens,
                durations=model.durations,
                sigma=0.02,
            )
        )

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)


def test_model_jaxtyping_dynamic_checks() -> None:
    model = _tiny_model()
    rng = jax.random.PRNGKey(0)
    feats = jnp.ones((2, 32, 80), dtype=jnp.float32)
    feat_lens = jnp.array([32, 24], dtype=jnp.int32)
    targets = jnp.ones((2, 3), dtype=jnp.int32)
    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]

    # Wrong feats rank (2D instead of 3D)
    with pytest.raises(jaxtyping.TypeCheckError):
        model.apply(
            {"params": params},
            jnp.ones((32, 80), dtype=jnp.float32),
            feat_lens,
            targets,
        )

    # Wrong targets dtype (float32 instead of int)
    with pytest.raises(jaxtyping.TypeCheckError):
        model.apply(
            {"params": params}, feats, feat_lens, targets.astype(jnp.float32)
        )


def test_streaming_causal_and_local_attention_mask() -> None:
    pad = jnp.array([[True, True, True, True, False]], dtype=jnp.bool_)
    mask = np.asarray(
        layers.build_attention_mask(pad, causal=True, left_context=1)
    )
    # shape (1, 1, 5, 5): query i attends to j in [i-1, i] intersected with valid keys [0..3]
    expected = np.array(
        [
            [True, False, False, False, False],  # i=0: {0}
            [True, True, False, False, False],  # i=1: {0, 1}
            [False, True, True, False, False],  # i=2: {1, 2}
            [False, False, True, True, False],  # i=3: {2, 3}
            [
                False,
                False,
                False,
                True,
                False,
            ],  # i=4 (padded query): {3} (j=4 masked)
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(mask[0, 0], expected)


def test_transformer_encoder_strict_causality_and_locality() -> None:
    enc = encoder.build_transformer_encoder(
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        conv_channels=16,
        dropout_rate=0.0,
        causal=True,
        left_context=2,
    )
    rng = jax.random.PRNGKey(123)
    # 64 raw frames -> 16 subsampled frames
    feats = jax.random.normal(rng, (1, 64, 16), dtype=jnp.float32)
    lens = jnp.array([64], dtype=jnp.int32)
    params = enc.init(rng, feats, lens, deterministic=True)["params"]

    out_ref, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc.apply({"params": params}, feats, lens, deterministic=True),
    )
    assert int(enc_lens[0]) == 16

    # 1. Strict causality: perturbing raw frames [32..63] must not affect subsampled frames [0..7]
    #    (at stride-2 causal convs, subsampled frame s=7 uses raw frames up to 4*7 = 28 < 32)
    feats_future_perturbed = feats.at[:, 32:, :].set(99.0)
    out_future, _ = cast(
        tuple[jax.Array, jax.Array],
        enc.apply(
            {"params": params}, feats_future_perturbed, lens, deterministic=True
        ),
    )
    np.testing.assert_allclose(
        np.asarray(out_ref[:, :8, :]),
        np.asarray(out_future[:, :8, :]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert not np.allclose(
        np.asarray(out_ref[:, 8:, :]), np.asarray(out_future[:, 8:, :])
    )

    # 2. Strict locality: with 2 layers and left_context=2, subsampled frame 15 depends on
    #    subsampled frames [11..15], whose causal 2-layer conv receptive field starts at
    #    4*11 - 6 = 38; perturbing early raw frames [0..20] must not affect frame 15.
    feats_past_perturbed = feats.at[:, :20, :].set(-99.0)
    out_past, _ = cast(
        tuple[jax.Array, jax.Array],
        enc.apply(
            {"params": params}, feats_past_perturbed, lens, deterministic=True
        ),
    )
    np.testing.assert_allclose(
        np.asarray(out_ref[:, 15:, :]),
        np.asarray(out_past[:, 15:, :]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert not np.allclose(
        np.asarray(out_ref[:, :5, :]), np.asarray(out_past[:, :5, :])
    )


def test_conformer_encoder_strict_causality_and_locality() -> None:
    enc = encoder.build_conformer_encoder(
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        conv_channels=16,
        conv_kernel_size=3,
        dropout_rate=0.0,
        causal=True,
        left_context=2,
    )
    assert isinstance(enc, protocols.Encoder)
    rng = jax.random.PRNGKey(321)
    # 80 raw frames -> 20 subsampled frames
    feats = jax.random.normal(rng, (1, 80, 16), dtype=jnp.float32)
    lens = jnp.array([80], dtype=jnp.int32)
    params = enc.init(rng, feats, lens, deterministic=True)["params"]

    out_ref, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc.apply({"params": params}, feats, lens, deterministic=True),
    )
    assert int(enc_lens[0]) == 20

    # 1. Strict causality: perturbing raw frames [32..79] must not affect subsampled frames [0..7]
    feats_future = feats.at[:, 32:, :].set(99.0)
    out_future, _ = cast(
        tuple[jax.Array, jax.Array],
        enc.apply({"params": params}, feats_future, lens, deterministic=True),
    )
    np.testing.assert_allclose(
        np.asarray(out_ref[:, :8, :]),
        np.asarray(out_future[:, :8, :]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert not np.allclose(
        np.asarray(out_ref[:, 8:, :]), np.asarray(out_future[:, 8:, :])
    )

    # 2. Strict locality: per layer receptive field is left_context (2) + (conv_kernel_size - 1) (2) = 4.
    #    Over 2 layers, frame 19 depends on subsampled frames [11..19], raw frames >= 4*11 - 6 = 38.
    feats_past = feats.at[:, :20, :].set(-99.0)
    out_past, _ = cast(
        tuple[jax.Array, jax.Array],
        enc.apply({"params": params}, feats_past, lens, deterministic=True),
    )
    np.testing.assert_allclose(
        np.asarray(out_ref[:, 19:, :]),
        np.asarray(out_past[:, 19:, :]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert not np.allclose(
        np.asarray(out_ref[:, :5, :]), np.asarray(out_past[:, :5, :])
    )


def test_conformer_lstm_step_equivalence_jit_grad_and_decode() -> None:
    model = tdt_model.TDTModel(
        encoder=encoder.build_conformer_encoder(
            d_model=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            conv_channels=16,
            conv_kernel_size=5,
            dropout_rate=0.1,
            causal=True,
            left_context=4,
        ),
        predictor=predictor.LSTMPredictionNetwork(
            vocab_size=28,
            embed_dim=16,
            hidden_dim=32,
            num_layers=2,
            dropout_rate=0.1,
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=28, num_durations=5, joint_dim=32, dropout_rate=0.1
        ),
        durations=(0, 1, 2, 3, 4),
    )
    assert isinstance(model.encoder, encoder.SpeechEncoder)
    assert isinstance(model.encoder.blocks, tuple)
    assert isinstance(model.encoder.blocks[0], encoder.ConformerEncoderLayer)
    assert isinstance(model.predictor, predictor.LSTMPredictionNetwork)
    assert isinstance(model.predictor, protocols.PredictionNetwork)

    rng = jax.random.PRNGKey(77)
    feats = jax.random.normal(rng, (2, 32, 80), dtype=jnp.float32)
    feat_lens = jnp.array([32, 24], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12], [5, 1, 9]], dtype=jnp.int32)
    tgt_lens = jnp.array([3, 2], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]

    # 1. Step-by-step LSTM decoding must match full-sequence training forward exactly
    tok_full, dur_full, _ = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, targets, deterministic=True
        ),
    )
    enc_mod = cast(nn.Module, model.encoder)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )
    pred_vec, state = cast(
        tuple[jax.Array, PyTree],
        pred_mod.apply({"params": params["predictor"]}, 2, method="init_state"),
    )
    for u in range(targets.shape[1] + 1):
        for t in range(enc_out.shape[1]):
            tok_step, dur_step = cast(
                tuple[jax.Array, jax.Array],
                join_mod.apply(
                    {"params": params["joiner"]},
                    enc_out[:, t, :],
                    pred_vec,
                    method="join_step",
                ),
            )
            np.testing.assert_allclose(
                np.asarray(tok_step),
                np.asarray(tok_full[:, t, u, :]),
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(dur_step),
                np.asarray(dur_full[:, t, u, :]),
                rtol=1e-5,
                atol=1e-5,
            )
        if u < targets.shape[1]:
            pred_vec, state = cast(
                tuple[jax.Array, PyTree],
                pred_mod.apply(
                    {"params": params["predictor"]},
                    targets[:, u],
                    state,
                    deterministic=True,
                    method="step",
                ),
            )

    # 2. End-to-end JIT + value_and_grad with dropout
    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        tok_l, dur_l, enc_l = cast(
            tuple[jax.Array, jax.Array, jax.Array],
            model.apply(
                {"params": p},
                feats,
                feat_lens,
                targets,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(99)},
            ),
        )
        return jnp.mean(
            loss.tdt_loss(
                tok_l,
                dur_l,
                targets,
                enc_l,
                tgt_lens,
                durations=model.durations,
                sigma=0.05,
            )
        )

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
    )

    # 3. Greedy and beam search decoding work unchanged through protocols
    decode_fns = step.make_decode_fns(model, params)
    g_res = reference.tdt_greedy_decode(
        enc_out[0], int(enc_lens[0]), decode_fns, durations=model.durations
    )
    b_res = reference.tdt_beam_search(
        enc_out[0],
        int(enc_lens[0]),
        decode_fns,
        durations=model.durations,
        beam_size=4,
    )
    assert isinstance(g_res.tokens, tuple)
    assert len(b_res) > 0


def test_conformer_lstm_bfloat16_and_8x_subsampling() -> None:
    model = tdt_model.TDTModel(
        encoder=encoder.build_conformer_encoder(
            d_model=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            conv_channels=16,
            conv_kernel_size=5,
            subsampling_factor=8,
            dropout_rate=0.1,
            causal=True,
            left_context=4,
            dtype=jnp.bfloat16,
        ),
        predictor=predictor.LSTMPredictionNetwork(
            vocab_size=28,
            embed_dim=16,
            hidden_dim=32,
            num_layers=1,
            dropout_rate=0.1,
            dtype=jnp.bfloat16,
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=28,
            num_durations=5,
            joint_dim=32,
            dropout_rate=0.1,
            dtype=jnp.bfloat16,
        ),
        durations=(0, 1, 2, 3, 4),
    )
    rng = jax.random.PRNGKey(55)
    feats = jax.random.normal(rng, (2, 64, 80), dtype=jnp.float32)
    feat_lens = jnp.array([64, 48], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12], [5, 1, 0]], dtype=jnp.int32)
    tgt_lens = jnp.array([3, 2], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]
    # Master parameters stay float32
    assert all(
        p.dtype == jnp.float32 for p in jax.tree_util.tree_leaves(params)
    )

    tok_l, dur_l, enc_l = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, targets, deterministic=True
        ),
    )
    assert tok_l.dtype == jnp.bfloat16
    assert tok_l.shape == (2, 8, 4, 28)
    np.testing.assert_array_equal(np.asarray(enc_l), np.array([8, 6]))

    loss_val = loss.tdt_loss(
        tok_l,
        dur_l,
        targets,
        enc_l,
        tgt_lens,
        durations=model.durations,
        sigma=0.05,
    )
    assert loss_val.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(loss_val)))


def test_local_transformer_predictor_kv_cache_equivalence_and_grad() -> None:
    model = tdt_model.TDTModel(
        encoder=encoder.build_conformer_encoder(
            d_model=32,
            num_heads=4,
            num_layers=1,
            d_ff=64,
            conv_channels=16,
            conv_kernel_size=5,
            subsampling_factor=8,
            dropout_rate=0.1,
            causal=True,
            left_context=4,
        ),
        predictor=predictor.LocalTransformerPredictionNetwork(
            vocab_size=28,
            embed_dim=16,
            hidden_dim=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            left_context=2,
            dropout_rate=0.1,
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=28, num_durations=5, joint_dim=32, dropout_rate=0.1
        ),
        durations=(0, 1, 2, 3, 4),
    )
    assert isinstance(
        model.predictor, predictor.LocalTransformerPredictionNetwork
    )
    assert isinstance(model.predictor, protocols.PredictionNetwork)

    rng = jax.random.PRNGKey(88)
    feats = jax.random.normal(rng, (2, 48, 80), dtype=jnp.float32)
    feat_lens = jnp.array([48, 40], dtype=jnp.int32)
    # 6 targets > pred_left_context=2 so KV-cache sliding window eviction is exercised
    targets = jnp.array(
        [[3, 7, 12, 4, 9, 2], [5, 1, 9, 8, 6, 3]], dtype=jnp.int32
    )
    tgt_lens = jnp.array([6, 5], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]

    tok_full, dur_full, _ = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, targets, deterministic=True
        ),
    )
    enc_mod = cast(nn.Module, model.encoder)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )
    pred_vec, state = cast(
        tuple[jax.Array, PyTree],
        pred_mod.apply({"params": params["predictor"]}, 2, method="init_state"),
    )
    for u in range(targets.shape[1] + 1):
        tok_step, dur_step = cast(
            tuple[jax.Array, jax.Array],
            join_mod.apply(
                {"params": params["joiner"]},
                enc_out[:, 0, :],
                pred_vec,
                method="join_step",
            ),
        )
        np.testing.assert_allclose(
            np.asarray(tok_step),
            np.asarray(tok_full[:, 0, u, :]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(dur_step),
            np.asarray(dur_full[:, 0, u, :]),
            rtol=1e-4,
            atol=1e-4,
        )
        if u < targets.shape[1]:
            pred_vec, state = cast(
                tuple[jax.Array, PyTree],
                pred_mod.apply(
                    {"params": params["predictor"]},
                    targets[:, u],
                    state,
                    deterministic=True,
                    method="step",
                ),
            )

    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        tok_l, dur_l, enc_l = cast(
            tuple[jax.Array, jax.Array, jax.Array],
            model.apply(
                {"params": p},
                feats,
                feat_lens,
                targets,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(101)},
            ),
        )
        return jnp.mean(
            loss.tdt_loss(
                tok_l,
                dur_l,
                targets,
                enc_l,
                tgt_lens,
                durations=model.durations,
                sigma=0.05,
            )
        )

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
    )

    decode_fns = step.make_decode_fns(model, params)
    g_res = reference.tdt_greedy_decode(
        enc_out[0], int(enc_lens[0]), decode_fns, durations=model.durations
    )
    b_res = reference.tdt_beam_search(
        enc_out[0],
        int(enc_lens[0]),
        decode_fns,
        durations=model.durations,
        beam_size=4,
    )
    assert isinstance(g_res.tokens, tuple)
    assert len(b_res) > 0


def test_v2_embedding_predictor_equivalence_and_hat_grad() -> None:
    """Verify build_v2_embed_predictor matches full/step outputs and trains with HAT-TDT."""
    model = tdt_model.TDTModel(
        encoder=encoder.build_conformer_encoder(
            d_model=24,
            num_heads=4,
            num_layers=2,
            d_ff=48,
            conv_channels=12,
            conv_kernel_size=5,
            subsampling_factor=8,
            causal=True,
            left_context=4,
            use_rope=False,
        ),
        predictor=predictor.build_v2_embed_predictor(
            vocab_size=16,
            embed_dim=16,
            hidden_dim=24,
            context_size=2,
            num_heads=4,
            dropout_rate=0.1,
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=16, num_durations=5, joint_dim=24, dropout_rate=0.1
        ),
        durations=(0, 1, 2, 3, 4),
        hat=True,
    )
    assert isinstance(model.predictor, predictor.WindowedPredictionNetwork)
    assert isinstance(model.predictor.pooler, predictor.MultiHeadPosPooler)
    assert isinstance(model.predictor, protocols.PredictionNetwork)
    assert model.hat is True

    rng = jax.random.PRNGKey(123)
    feats = jax.random.normal(rng, (2, 48, 80), dtype=jnp.float32)
    feat_lens = jnp.array([48, 40], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12, 4, 9], [5, 1, 9, 8, 6]], dtype=jnp.int32)
    tgt_lens = jnp.array([5, 4], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]
    tok_full, dur_full, _ = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        model.apply(
            {"params": params}, feats, feat_lens, targets, deterministic=True
        ),
    )
    enc_mod = cast(nn.Module, model.encoder)
    pred_mod = cast(nn.Module, model.predictor)
    join_mod = cast(nn.Module, model.joiner)
    enc_out, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]}, feats, feat_lens, deterministic=True
        ),
    )
    pred_vec, state = cast(
        tuple[jax.Array, PyTree],
        pred_mod.apply({"params": params["predictor"]}, 2, method="init_state"),
    )
    for u in range(targets.shape[1] + 1):
        tok_step, dur_step = cast(
            tuple[jax.Array, jax.Array],
            join_mod.apply(
                {"params": params["joiner"]},
                enc_out[:, 0, :],
                pred_vec,
                method="join_step",
            ),
        )
        np.testing.assert_allclose(
            np.asarray(tok_step),
            np.asarray(tok_full[:, 0, u, :]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(dur_step),
            np.asarray(dur_full[:, 0, u, :]),
            rtol=1e-4,
            atol=1e-4,
        )
        if u < targets.shape[1]:
            pred_vec, state = cast(
                tuple[jax.Array, PyTree],
                pred_mod.apply(
                    {"params": params["predictor"]},
                    targets[:, u],
                    state,
                    deterministic=True,
                    method="step",
                ),
            )

    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        tok_l, dur_l, enc_l = cast(
            tuple[jax.Array, jax.Array, jax.Array],
            model.apply(
                {"params": p},
                feats,
                feat_lens,
                targets,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(202)},
            ),
        )
        return jnp.mean(
            loss.tdt_loss(
                tok_l,
                dur_l,
                targets,
                enc_l,
                tgt_lens,
                durations=model.durations,
                sigma=0.05,
                hat=True,
            )
        )

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
    )

    decode_fns = step.make_decode_fns(model, params)
    g_res = reference.tdt_greedy_decode(
        enc_out[0], int(enc_lens[0]), decode_fns, durations=model.durations
    )
    b_res = reference.tdt_beam_search(
        enc_out[0],
        int(enc_lens[0]),
        decode_fns,
        durations=model.durations,
        beam_size=4,
    )
    assert isinstance(g_res.tokens, tuple)
    assert len(b_res) > 0


@pytest.mark.parametrize("encoder_type", ["transformer", "conformer"])
@pytest.mark.parametrize("remat", [False, True])
def test_remat_scan_encoder_causality_and_grad(
    encoder_type: str, remat: bool
) -> None:
    """Verify encoder.ScannedBlockStack (nn.remat_scan) stacks params, keeps strict causality, and diffs cleanly."""
    num_layers = 3
    enc = (
        encoder.build_transformer_encoder(
            d_model=24,
            num_heads=4,
            num_layers=num_layers,
            d_ff=48,
            conv_channels=12,
            subsampling_factor=4,
            dropout_rate=0.1,
            causal=True,
            left_context=2,
            scan_layers=True,
            remat=remat,
            dtype=jnp.bfloat16,
        )
        if encoder_type == "transformer"
        else encoder.build_conformer_encoder(
            d_model=24,
            num_heads=4,
            num_layers=num_layers,
            d_ff=48,
            conv_channels=12,
            conv_kernel_size=3,
            subsampling_factor=4,
            dropout_rate=0.1,
            causal=True,
            left_context=2,
            scan_layers=True,
            remat=remat,
            dtype=jnp.bfloat16,
        )
    )
    model = tdt_model.TDTModel(
        encoder=enc,
        predictor=predictor.build_stateless_predictor(
            vocab_size=16, embed_dim=16, context_size=2, dtype=jnp.bfloat16
        ),
        joiner=joiner.TDTJoiner(
            vocab_size=16,
            num_durations=5,
            joint_dim=24,
            dropout_rate=0.1,
            dtype=jnp.bfloat16,
        ),
        durations=(0, 1, 2, 3, 4),
        hat=True,
    )
    assert isinstance(model.encoder, encoder.SpeechEncoder)
    assert isinstance(model.encoder.blocks, encoder.ScannedBlockStack)

    rng = jax.random.PRNGKey(404)
    feats = jax.random.normal(rng, (2, 64, 16), dtype=jnp.float32)
    feat_lens = jnp.array([64, 48], dtype=jnp.int32)
    targets = jnp.array([[3, 7, 12], [5, 1, 0]], dtype=jnp.int32)
    tgt_lens = jnp.array([3, 2], dtype=jnp.int32)

    params = model.init(rng, feats, feat_lens, targets, deterministic=True)[
        "params"
    ]
    # All block parameters must be stacked along axis 0 with leading dim == num_layers
    block_leaves = jax.tree_util.tree_leaves(params["encoder"]["blocks"])
    assert len(block_leaves) > 0
    assert all(leaf.shape[0] == num_layers for leaf in block_leaves)
    assert all(leaf.dtype == jnp.float32 for leaf in block_leaves)

    # Strict causality: perturbing future frames [32..63] must not affect subsampled frames [0..7]
    enc_mod = cast(nn.Module, model.encoder)
    out_ref, enc_lens = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]},
            feats[:1],
            feat_lens[:1],
            deterministic=True,
        ),
    )
    assert int(enc_lens[0]) == 16
    feats_future = feats[:1].at[:, 32:, :].set(99.0)
    out_future, _ = cast(
        tuple[jax.Array, jax.Array],
        enc_mod.apply(
            {"params": params["encoder"]},
            feats_future,
            feat_lens[:1],
            deterministic=True,
        ),
    )
    np.testing.assert_allclose(
        np.asarray(out_ref[:, :8, :], dtype=np.float32),
        np.asarray(out_future[:, :8, :], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    assert not np.allclose(
        np.asarray(out_ref[:, 8:, :], dtype=np.float32),
        np.asarray(out_future[:, 8:, :], dtype=np.float32),
    )

    # End-to-end JIT + value_and_grad with dropout under remat_scan
    @jax.jit
    def loss_fn(p: dict) -> jax.Array:
        tok_l, dur_l, enc_l = cast(
            tuple[jax.Array, jax.Array, jax.Array],
            model.apply(
                {"params": p},
                feats,
                feat_lens,
                targets,
                deterministic=False,
                rngs={"dropout": jax.random.PRNGKey(505)},
            ),
        )
        return jnp.mean(
            loss.tdt_loss(
                tok_l,
                dur_l,
                targets,
                enc_l,
                tgt_lens,
                durations=model.durations,
                sigma=0.05,
                hat=True,
            )
        )

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert jnp.isfinite(val)
    assert all(
        bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
    )
