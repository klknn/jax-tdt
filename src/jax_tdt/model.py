"""Composable Token-and-Duration Transducer (TDT) ASR model in Flax Linen."""

from __future__ import annotations

import flax.linen as nn
import jaxtyping
from jaxtyping import Array, Float, Int
import typeguard

from jax_tdt import protocols


class TDTModel(nn.Module):
    """Minimal Flax container wiring protocol-typed encoder, predictor, and joiner.

    Decoders and inference callers invoke `model.encoder`, `model.predictor`,
    and `model.joiner` directly on `params["encoder"]`, `params["predictor"]`,
    and `params["joiner"]`.
    """

    encoder: protocols.Encoder
    predictor: protocols.PredictionNetwork
    joiner: protocols.Joiner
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
                f"Mismatched durations: len={len(self.durations)}, "
                f"joiner={self.joiner.num_durations}"
            )

    @property
    def vocab_size(self) -> int:
        return self.joiner.vocab_size

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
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
