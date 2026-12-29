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

_DTYPE_MAP: dict[str, Any] = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}


@dataclass(frozen=True)
class TDTConfig:
    """Configuration for building a :class:`TDTModel`."""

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

    # Compute precision ("float32" or "bfloat16"; master weights & loss remain float32)
    compute_dtype: str = "float32"


class TDTModel(nn.Module):
    """End-to-end Token-and-Duration Transducer assembled from protocol-typed modules."""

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
                f"Mismatched blank_id: model={self.blank_id}, predictor={self.predictor.blank_id}"
            )
        if len(self.durations) != self.joiner.num_durations:
            raise ValueError(
                f"Mismatched durations: len={len(self.durations)}, joiner={self.joiner.num_durations}"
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
        enc_out, enc_lengths = self.encoder(feats, feat_lengths, deterministic=deterministic)
        pred_out = self.predictor(targets, deterministic=deterministic)
        token_logits, duration_logits = self.joiner(enc_out, pred_out, deterministic=deterministic)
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


def _build_encoder(cfg: TDTConfig, dtype: Any) -> EncoderProtocol:
    common: dict[str, Any] = dict(
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        d_ff=cfg.d_ff,
        conv_channels=cfg.conv_channels,
        dropout_rate=cfg.encoder_dropout,
        causal=cfg.causal,
        left_context=cfg.left_context,
        right_context=cfg.right_context,
        subsampling_factor=cfg.subsampling_factor,
        use_rope=cfg.use_rope,
        dtype=dtype,
    )
    if cfg.encoder_type == "transformer":
        return TransformerEncoder(**common)
    if cfg.encoder_type == "conformer":
        return ConformerEncoder(**common, conv_kernel_size=cfg.conv_kernel_size)
    raise ValueError(f"Unknown encoder_type {cfg.encoder_type!r}; expected 'transformer' or 'conformer'")


def _build_predictor(cfg: TDTConfig, dtype: Any) -> PredictionNetworkProtocol:
    base: dict[str, Any] = dict(
        vocab_size=cfg.vocab_size, embed_dim=cfg.pred_embed_dim, blank_id=cfg.blank_id, dtype=dtype
    )
    if cfg.predictor_type == "stateless":
        return StatelessPredictionNetwork(**base, context_size=cfg.pred_context_size)
    if cfg.predictor_type == "v2_embed":
        return V2EmbeddingPredictionNetwork(
            **base,
            hidden_dim=cfg.pred_hidden_dim,
            context_size=cfg.pred_context_size,
            num_heads=cfg.pred_num_heads,
            dropout_rate=cfg.pred_dropout,
        )
    if cfg.predictor_type == "lstm":
        return LSTMPredictionNetwork(
            **base,
            hidden_dim=cfg.pred_hidden_dim,
            num_layers=cfg.pred_num_layers,
            dropout_rate=cfg.pred_dropout,
        )
    if cfg.predictor_type == "local_transformer":
        return LocalTransformerPredictionNetwork(
            **base,
            hidden_dim=cfg.pred_hidden_dim,
            num_heads=cfg.pred_num_heads,
            num_layers=cfg.pred_num_layers,
            d_ff=cfg.pred_d_ff,
            left_context=cfg.pred_left_context,
            dropout_rate=cfg.pred_dropout,
            use_rope=cfg.use_rope,
        )
    raise ValueError(
        f"Unknown predictor_type {cfg.predictor_type!r}; "
        "expected 'stateless', 'v2_embed', 'lstm', or 'local_transformer'"
    )


def build_tdt_model(config: TDTConfig) -> TDTModel:
    """Construct a :class:`TDTModel` from :class:`TDTConfig`."""
    if config.compute_dtype not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported compute_dtype {config.compute_dtype!r}; expected 'float32' or 'bfloat16'"
        )
    dtype = _DTYPE_MAP[config.compute_dtype]
    return TDTModel(
        encoder=_build_encoder(config, dtype),
        predictor=_build_predictor(config, dtype),
        joiner=TDTJoiner(
            vocab_size=config.vocab_size,
            num_durations=len(config.durations),
            joint_dim=config.joint_dim,
            dropout_rate=config.joint_dropout,
            dtype=dtype,
        ),
        durations=config.durations,
        blank_id=config.blank_id,
        hat=config.hat,
    )
