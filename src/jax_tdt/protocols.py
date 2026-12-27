"""Structural Protocol abstractions for every pluggable component of the TDT ASR pipeline.

Components defined here are loosely coupled and can be swapped independently:
- Model components: :class:`EncoderProtocol`, :class:`PredictionNetworkProtocol`,
  :class:`JoinerProtocol`
- Text tokenization: :class:`TokenizerProtocol`
- Acoustic frontend & augmentation: :class:`FeatureExtractorProtocol`,
  :class:`WaveformAugmentProtocol`, :class:`FeatureAugmentProtocol`
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np

from jax_tdt.types import Array, Float, Int, PRNGKeyArray, PyTree


@runtime_checkable
class EncoderProtocol(Protocol):
    """Acoustic encoder mapping padded input features to subsampled representations."""

    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch sub_time enc_dim"], Int[Array, "batch"]]:
        """Encode acoustic features and return ``(enc_out, enc_lengths)``."""
        ...


@runtime_checkable
class PredictionNetworkProtocol(Protocol):
    """Transducer prediction network (stateless embedding-only or recurrent).

    Exposes both full-sequence forward computation (for training) and opaque
    single-step state transitions (``init_state`` / ``step``) for decoding.
    """

    vocab_size: int
    blank_id: int

    def __call__(
        self,
        targets: Int[Array, "batch target"],
        deterministic: bool = True,
    ) -> Float[Array, "batch target_plus_1 pred_dim"]:
        """Compute prediction representations for history indices u = 0 .. U."""
        ...

    def init_state(
        self,
        batch_size: int,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Return initial (u = 0) prediction vector and opaque decoder state."""
        ...

    def step(
        self,
        token: Int[Array, "batch"],
        state: PyTree,
        deterministic: bool = True,
    ) -> tuple[Float[Array, "batch pred_dim"], PyTree]:
        """Advance prediction state by one emitted non-blank token."""
        ...


@runtime_checkable
class JoinerProtocol(Protocol):
    """TDT joint network combining encoder and predictor outputs into token & duration logits."""

    vocab_size: int
    num_durations: int

    def __call__(
        self,
        enc_out: Float[Array, "batch time enc_dim"],
        pred_out: Float[Array, "batch target_plus_1 pred_dim"],
        deterministic: bool = True,
    ) -> tuple[
        Float[Array, "batch time target_plus_1 vocab"],
        Float[Array, "batch time target_plus_1 num_durations"],
    ]:
        """Compute full (B, T, U+1, ...) token and duration logits for training."""
        ...

    def join_step(
        self,
        enc_frame: Float[Array, "batch enc_dim"],
        pred_vec: Float[Array, "batch pred_dim"],
    ) -> tuple[
        Float[Array, "batch vocab"],
        Float[Array, "batch num_durations"],
    ]:
        """Compute single-step (B, ...) token and duration logits for decoding."""
        ...


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Bidirectional text <-> token-ID converter (character, BPE, phoneme, etc.)."""

    blank_id: int

    @property
    def vocab_size(self) -> int:
        """Total number of output symbols including ``blank_id``."""
        ...

    def encode(self, text: str) -> list[int]:
        """Encode normalized text into a sequence of non-blank token IDs."""
        ...

    def decode(self, ids: Sequence[int]) -> str:
        """Decode a sequence of token IDs back into text, omitting blank tokens."""
        ...


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    """Acoustic frontend mapping a 1D float32 waveform to a 2D (time, feat) array."""

    @property
    def sample_rate(self) -> int:
        """Expected input audio sample rate in Hz."""
        ...

    @property
    def feature_dim(self) -> int:
        """Output feature dimension per frame."""
        ...

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        """Extract acoustic features of shape ``(time, feature_dim)``."""
        ...


@runtime_checkable
class WaveformAugmentProtocol(Protocol):
    """Offline/CPU waveform-level augmentation producing one or more ``(suffix, wav)`` views."""

    def __call__(self, waveform: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Return augmented waveform variants tagged with utterance-ID suffixes."""
        ...


@runtime_checkable
class FeatureAugmentProtocol(Protocol):
    """On-device JAX feature-level augmentation (e.g. SpecAugment) applied during training."""

    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> Float[Array, "batch time feat"]:
        """Return augmented features preserving shape and zeroing padded frames."""
        ...


_BatchT = TypeVar("_BatchT", covariant=True)


@runtime_checkable
class DataLoaderProtocol(Protocol[_BatchT]):
    """Iterable mini-batch loader (e.g. pygrain-backed or custom)."""

    def __iter__(self) -> Iterator[_BatchT]:
        """Yield padded mini-batches for one epoch."""
        ...

    def __len__(self) -> int:
        """Return the number of mini-batches yielded per epoch."""
        ...


__all__ = [
    "DataLoaderProtocol",
    "EncoderProtocol",
    "FeatureAugmentProtocol",
    "FeatureExtractorProtocol",
    "JoinerProtocol",
    "PredictionNetworkProtocol",
    "TokenizerProtocol",
    "WaveformAugmentProtocol",
]
