"""Composable Token-and-Duration Transducer (TDT) ASR model in Flax Linen."""

from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn

from jax_tdt.encoder import TransformerEncoder
from jax_tdt.joiner import TDTJoiner
from jax_tdt.predictor import StatelessPredictionNetwork
from jax_tdt.protocols import EncoderProtocol, JoinerProtocol, PredictionNetworkProtocol
from jax_tdt.types import Array, Float, Int, PyTree, typechecked


@dataclass(frozen=True)
class TDTConfig:
    """Configuration for the default Transformer + Stateless Predictor TDT model."""

    vocab_size: int = 28
    blank_id: int = 0
    durations: tuple[int, ...] = (0, 1, 2, 3, 4)

    # Transformer encoder
    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 6
    d_ff: int = 768
    conv_channels: int = 64
    encoder_dropout: float = 0.15
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None

    # Stateless (embedding-only) prediction network
    pred_embed_dim: int = 64
    pred_context_size: int = 2

    # Joint network
    joint_dim: int = 256
    joint_dropout: float = 0.15


class TDTModel(nn.Module):
    """End-to-end Token-and-Duration Transducer assembled from protocol-typed modules.

    Any Flax Linen modules satisfying :class:`EncoderProtocol`,
    :class:`PredictionNetworkProtocol`, and :class:`JoinerProtocol` can be
    injected into ``TDTModel`` without modifying this class or the decoders.
    """

    encoder: EncoderProtocol
    predictor: PredictionNetworkProtocol
    joiner: JoinerProtocol
    durations: tuple[int, ...] = (0, 1, 2, 3, 4)
    blank_id: int = 0

    def setup(self) -> None:
        if self.predictor.vocab_size != self.joiner.vocab_size:
            raise ValueError(
                f"Mismatched vocab_size: predictor={self.predictor.vocab_size}, "
                f"joiner={self.joiner.vocab_size}"
            )
        if self.predictor.blank_id != self.blank_id:
            raise ValueError(
                f"Mismatched blank_id: model={self.blank_id}, "
                f"predictor={self.predictor.blank_id}"
            )
        if len(self.durations) != self.joiner.num_durations:
            raise ValueError(
                f"Mismatched durations: len(durations)={len(self.durations)}, "
                f"joiner.num_durations={self.joiner.num_durations}"
            )

    @property
    def vocab_size(self) -> int:
        return self.joiner.vocab_size

    @typechecked
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> tuple[
        Float[Array, "batch sub_time target_plus_1 vocab"],
        Float[Array, "batch sub_time target_plus_1 num_durations"],
        Int[Array, "batch"],
    ]:
        enc_out, enc_lengths = self.encoder(
            feats, feat_lengths, deterministic=deterministic
        )
        pred_out = self.predictor(targets, deterministic=deterministic)
        token_logits, duration_logits = self.joiner(
            enc_out, pred_out, deterministic=deterministic
        )
        return token_logits, duration_logits, enc_lengths

    @typechecked
    def encode(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]]:
        return self.encoder(feats, feat_lengths, deterministic=deterministic)

    @typechecked
    def init_pred_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        return self.predictor.init_state(batch_size)

    @typechecked
    def pred_step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        return self.predictor.step(token, state, deterministic=deterministic)

    @typechecked
    def join_step(
        self,
        enc_frame: Float[Array, "batch enc_dim"],
        pred_vec: Float[Array, "batch pred_dim"],
    ) -> tuple[Float[Array, "batch vocab"], Float[Array, "batch num_durations"]]:
        return self.joiner.join_step(enc_frame, pred_vec)


def build_tdt_model(config: TDTConfig) -> TDTModel:
    """Construct the default Transformer + Stateless Predictor + TDTJoiner model."""
    encoder = TransformerEncoder(
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        d_ff=config.d_ff,
        conv_channels=config.conv_channels,
        dropout_rate=config.encoder_dropout,
        causal=config.causal,
        left_context=config.left_context,
        right_context=config.right_context,
    )
    predictor = StatelessPredictionNetwork(
        vocab_size=config.vocab_size,
        embed_dim=config.pred_embed_dim,
        context_size=config.pred_context_size,
        blank_id=config.blank_id,
    )
    joiner = TDTJoiner(
        vocab_size=config.vocab_size,
        num_durations=len(config.durations),
        joint_dim=config.joint_dim,
        dropout_rate=config.joint_dropout,
    )
    return TDTModel(
        encoder=encoder,
        predictor=predictor,
        joiner=joiner,
        durations=config.durations,
        blank_id=config.blank_id,
    )
