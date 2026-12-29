"""Composable Token-and-Duration Transducer (TDT) ASR model in Flax Linen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax.numpy as jnp

from jax_tdt.encoder import ConformerEncoder, TransformerEncoder
from jax_tdt.joiner import TDTJoiner
from jax_tdt.predictor import (
    LSTMPredictionNetwork,
    LocalTransformerPredictionNetwork,
    StatelessPredictionNetwork,
    V2EmbeddingPredictionNetwork,
)
from jax_tdt.protocols import EncoderProtocol, JoinerProtocol, PredictionNetworkProtocol
from jax_tdt.types import Array, Float, Int, PyTree, typechecked


@dataclass(frozen=True)
class TDTConfig:
    """Configuration for the default Transformer + Stateless Predictor TDT model."""

    vocab_size: int = 28
    blank_id: int = 0
    durations: tuple[int, ...] = (0, 1, 2, 3, 4)

    # Acoustic encoder ("transformer" or "conformer")
    encoder_type: str = "transformer"
    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 6
    d_ff: int = 768
    conv_channels: int = 64
    conv_kernel_size: int = 15
    subsampling_factor: int = 4
    encoder_dropout: float = 0.15
    causal: bool = False
    left_context: int | None = None
    right_context: int | None = None
    use_rope: bool = True

    # Prediction network ("stateless", "v2_embed", "lstm", or "local_transformer")
    predictor_type: str = "stateless"
    pred_embed_dim: int = 64
    pred_context_size: int = 2
    pred_hidden_dim: int = 320
    pred_num_layers: int = 2
    pred_num_heads: int = 4
    pred_d_ff: int = 512
    pred_left_context: int = 8
    pred_dropout: float = 0.1

    # Joint network & output factorization
    joint_dim: int = 256
    joint_dropout: float = 0.15
    hat: bool = False

    # Compute precision ("float32" or "bfloat16"; params & loss remain float32)
    compute_dtype: str = "float32"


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
    hat: bool = False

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


def _resolve_compute_dtype(name: str) -> Any:
    if name == "float32":
        return jnp.float32
    if name == "bfloat16":
        return jnp.bfloat16
    raise ValueError(f"Unsupported compute_dtype {name!r}; expected 'float32' or 'bfloat16'")


def build_tdt_model(config: TDTConfig) -> TDTModel:
    """Construct a TDTModel with configured encoder (transformer/conformer) and predictor (stateless/lstm)."""
    dtype = _resolve_compute_dtype(config.compute_dtype)
    encoder: EncoderProtocol
    if config.encoder_type == "transformer":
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
            subsampling_factor=config.subsampling_factor,
            use_rope=config.use_rope,
            dtype=dtype,
        )
    elif config.encoder_type == "conformer":
        encoder = ConformerEncoder(
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_ff=config.d_ff,
            conv_channels=config.conv_channels,
            conv_kernel_size=config.conv_kernel_size,
            dropout_rate=config.encoder_dropout,
            causal=config.causal,
            left_context=config.left_context,
            right_context=config.right_context,
            subsampling_factor=config.subsampling_factor,
            use_rope=config.use_rope,
            dtype=dtype,
        )
    else:
        raise ValueError(
            f"Unknown encoder_type {config.encoder_type!r}; expected 'transformer' or 'conformer'"
        )

    predictor: PredictionNetworkProtocol
    if config.predictor_type == "stateless":
        predictor = StatelessPredictionNetwork(
            vocab_size=config.vocab_size,
            embed_dim=config.pred_embed_dim,
            context_size=config.pred_context_size,
            blank_id=config.blank_id,
            dtype=dtype,
        )
    elif config.predictor_type == "lstm":
        predictor = LSTMPredictionNetwork(
            vocab_size=config.vocab_size,
            embed_dim=config.pred_embed_dim,
            hidden_dim=config.pred_hidden_dim,
            num_layers=config.pred_num_layers,
            dropout_rate=config.pred_dropout,
            blank_id=config.blank_id,
            dtype=dtype,
        )
    elif config.predictor_type == "v2_embed":
        predictor = V2EmbeddingPredictionNetwork(
            vocab_size=config.vocab_size,
            embed_dim=config.pred_embed_dim,
            hidden_dim=config.pred_hidden_dim,
            context_size=config.pred_context_size,
            num_heads=config.pred_num_heads,
            dropout_rate=config.pred_dropout,
            blank_id=config.blank_id,
            dtype=dtype,
        )
    elif config.predictor_type == "local_transformer":
        predictor = LocalTransformerPredictionNetwork(
            vocab_size=config.vocab_size,
            embed_dim=config.pred_embed_dim,
            hidden_dim=config.pred_hidden_dim,
            num_heads=config.pred_num_heads,
            num_layers=config.pred_num_layers,
            d_ff=config.pred_d_ff,
            left_context=config.pred_left_context,
            dropout_rate=config.pred_dropout,
            blank_id=config.blank_id,
            use_rope=config.use_rope,
            dtype=dtype,
        )
    else:
        raise ValueError(
            f"Unknown predictor_type {config.predictor_type!r}; "
            "expected 'stateless', 'v2_embed', 'lstm', or 'local_transformer'"
        )

    joiner = TDTJoiner(
        vocab_size=config.vocab_size,
        num_durations=len(config.durations),
        joint_dim=config.joint_dim,
        dropout_rate=config.joint_dropout,
        dtype=dtype,
    )
    return TDTModel(
        encoder=encoder,
        predictor=predictor,
        joiner=joiner,
        durations=config.durations,
        blank_id=config.blank_id,
        hat=config.hat,
    )
