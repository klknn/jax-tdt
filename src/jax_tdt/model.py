"""Composable Token-and-Duration Transducer (TDT) ASR model in Flax Linen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Int, jaxtyped
from typeguard import typechecked

from jax_tdt.encoder import build_conformer_encoder, build_transformer_encoder
from jax_tdt.joiner import TDTJoiner
from jax_tdt.predictor import (
    LocalTransformerPredictionNetwork,
    LSTMPredictionNetwork,
    build_stateless_predictor,
    build_v2_embed_predictor,
)
from jax_tdt.protocols import Encoder, Joiner, PredictionNetwork

_DTYPE_MAP: dict[str, DTypeLike] = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
}


@dataclass(frozen=True)
class TDTConfig:
    """Configuration for building a `TDTModel`."""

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
    scan_layers: bool = False
    remat: bool = False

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
    """Minimal Flax container wiring protocol-typed encoder, predictor, and joiner.

    Decoders and inference callers invoke `model.encoder`, `model.predictor`,
    and `model.joiner` directly on `params["encoder"]`, `params["predictor"]`,
    and `params["joiner"]`.
    """

    encoder: Encoder
    predictor: PredictionNetwork
    joiner: Joiner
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

    @jaxtyped(typechecker=typechecked)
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


def build_tdt_model(config: TDTConfig) -> TDTModel:
    """Compose a `TDTModel` from `TDTConfig`."""
    if config.compute_dtype not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported compute_dtype {config.compute_dtype!r}; expected 'float32' or 'bfloat16'"
        )
    dtype = _DTYPE_MAP[config.compute_dtype]

    enc_kwargs: dict[str, Any] = dict(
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
        scan_layers=config.scan_layers,
        remat=config.remat,
        dtype=dtype,
    )
    if config.encoder_type == "transformer":
        encoder: Encoder = build_transformer_encoder(**enc_kwargs)
    elif config.encoder_type == "conformer":
        encoder = build_conformer_encoder(
            **enc_kwargs, conv_kernel_size=config.conv_kernel_size
        )
    else:
        raise ValueError(
            f"Unknown encoder_type {config.encoder_type!r}; expected 'transformer' or 'conformer'"
        )

    pred_base: dict[str, Any] = dict(
        vocab_size=config.vocab_size,
        embed_dim=config.pred_embed_dim,
        blank_id=config.blank_id,
        dtype=dtype,
    )
    if config.predictor_type == "stateless":
        predictor: PredictionNetwork = build_stateless_predictor(
            **pred_base, context_size=config.pred_context_size
        )
    elif config.predictor_type == "v2_embed":
        predictor = build_v2_embed_predictor(
            **pred_base,
            hidden_dim=config.pred_hidden_dim,
            context_size=config.pred_context_size,
            num_heads=config.pred_num_heads,
            dropout_rate=config.pred_dropout,
        )
    elif config.predictor_type == "lstm":
        predictor = LSTMPredictionNetwork(
            **pred_base,
            hidden_dim=config.pred_hidden_dim,
            num_layers=config.pred_num_layers,
            dropout_rate=config.pred_dropout,
        )
    elif config.predictor_type == "local_transformer":
        predictor = LocalTransformerPredictionNetwork(
            **pred_base,
            hidden_dim=config.pred_hidden_dim,
            num_heads=config.pred_num_heads,
            num_layers=config.pred_num_layers,
            d_ff=config.pred_d_ff,
            left_context=config.pred_left_context,
            dropout_rate=config.pred_dropout,
            use_rope=config.use_rope,
        )
    else:
        raise ValueError(
            f"Unknown predictor_type {config.predictor_type!r}; "
            "expected 'stateless', 'v2_embed', 'lstm', or 'local_transformer'"
        )

    return TDTModel(
        encoder=encoder,
        predictor=predictor,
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
