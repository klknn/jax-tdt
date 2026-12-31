"""Acoustic feature extraction (Log-Mel Fbank), speed perturbation, and SpecAugment.

Concrete implementations of `FeatureExtractor`, `WaveformAugment`,
and `FeatureAugment`.
"""

from __future__ import annotations

import dataclasses
import fractions

import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, Int, PRNGKeyArray
import numpy as np
from scipy import signal
import typeguard


@dataclasses.dataclass(frozen=True)
class FeatureConfig:
    """Log-Mel filterbank extraction hyperparameters."""

    sample_rate: int = 16000
    n_mels: int = 80
    win_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    n_fft: int = 512
    preemph: float = 0.97
    f_min: float = 20.0
    f_max: float = 7600.0
    cmvn: bool = True


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Create triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_min = float(_hz_to_mel(np.array(f_min)))
    mel_max = float(_hz_to_mel(np.array(f_max)))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = (
            hz_points[m],
            hz_points[m + 1],
            hz_points[m + 2],
        )
        left_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        right_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        fb[:, m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    return fb


def speed_perturb(waveform: np.ndarray, factor: float) -> np.ndarray:
    """Resample waveform to change playback speed by `factor` (e.g., 0.9 or 1.1)."""
    if abs(factor - 1.0) < 1e-6:
        return waveform.astype(np.float32, copy=False)
    frac = fractions.Fraction(1.0 / factor).limit_denominator(20)
    out = signal.resample_poly(
        waveform.astype(np.float32, copy=False),
        frac.numerator,
        frac.denominator,
    )
    return out.astype(np.float32, copy=False)


def extract_log_mel_fbank(
    waveform: np.ndarray,
    config: FeatureConfig | None = None,
    mel_fb: np.ndarray | None = None,
) -> np.ndarray:
    """Extract per-utterance normalized Log-Mel filterbank features of shape (T, n_mels)."""
    cfg = config or FeatureConfig()
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim != 1:
        raise ValueError(f"Expected 1D waveform, got shape {wav.shape}")

    if cfg.preemph > 0.0 and len(wav) > 1:
        wav = np.concatenate([wav[:1], wav[1:] - cfg.preemph * wav[:-1]])

    win_len = int(round(cfg.sample_rate * cfg.win_length_ms / 1000.0))
    hop_len = int(round(cfg.sample_rate * cfg.hop_length_ms / 1000.0))

    if len(wav) < win_len:
        wav = np.pad(wav, (0, win_len - len(wav)))

    num_frames = 1 + (len(wav) - win_len) // hop_len
    strides = (wav.strides[0] * hop_len, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        wav, shape=(num_frames, win_len), strides=strides
    ).copy()

    window = np.hanning(win_len).astype(np.float32)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=cfg.n_fft, axis=-1)
    power_spec = (spec.real**2 + spec.imag**2).astype(np.float32)

    if mel_fb is None:
        mel_fb = build_mel_filterbank(
            cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, cfg.f_max
        )

    mel_spec = power_spec @ mel_fb
    log_mel = np.log(np.maximum(mel_spec, 1e-6)).astype(np.float32)

    if cfg.cmvn:
        mean = log_mel.mean(axis=0, keepdims=True)
        std = log_mel.std(axis=0, keepdims=True)
        log_mel = (log_mel - mean) / (std + 1e-5)

    return log_mel


class LogMelFeatureExtractor:
    """Stateful-cache Log-Mel frontend satisfying `FeatureExtractor`."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self._mel_fb = build_mel_filterbank(
            self.config.sample_rate,
            self.config.n_fft,
            self.config.n_mels,
            self.config.f_min,
            self.config.f_max,
        )

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    @property
    def feature_dim(self) -> int:
        return self.config.n_mels

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        return extract_log_mel_fbank(
            waveform, config=self.config, mel_fb=self._mel_fb
        )


@dataclasses.dataclass(frozen=True)
class SpeedPerturbAugment:
    """Multi-speed waveform augmentation satisfying `WaveformAugment`."""

    factors: tuple[float, ...] = (0.9, 1.0, 1.1)

    def __call__(self, waveform: np.ndarray) -> list[tuple[str, np.ndarray]]:
        views: list[tuple[str, np.ndarray]] = []
        for factor in self.factors:
            suffix = "" if abs(factor - 1.0) < 1e-6 else f"_sp{factor:.1f}"
            views.append((suffix, speed_perturb(waveform, factor)))
        return views


@dataclasses.dataclass(frozen=True)
class IdentityWaveformAugment:
    """No-op waveform augmentation satisfying `WaveformAugment`."""

    def __call__(self, waveform: np.ndarray) -> list[tuple[str, np.ndarray]]:
        return [("", waveform.astype(np.float32, copy=False))]


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def spec_augment(
    feats: Float[Array, "batch time feat"],
    feat_lengths: Int[Array, "batch"],
    rng: PRNGKeyArray,
    freq_mask_param: int = 15,
    num_freq_masks: int = 2,
    time_mask_param: int = 35,
    num_time_masks: int = 2,
    max_time_mask_ratio: float = 0.15,
) -> Float[Array, "batch time feat"]:
    """Apply SpecAugment (frequency and time masking) in pure JAX."""
    batch, time_len, feat_dim = feats.shape
    out = feats

    freq_grid = jnp.arange(feat_dim)[None, :]  # (1, F)
    time_grid = jnp.arange(time_len)[None, :]  # (1, T)

    for _ in range(num_freq_masks):
        rng, k_w, k_s = jax.random.split(rng, 3)
        f_w = jax.random.randint(k_w, (batch, 1), 0, freq_mask_param + 1)
        max_start = jnp.maximum(1, feat_dim - f_w)
        f_s = (jax.random.uniform(k_s, (batch, 1)) * max_start).astype(
            jnp.int32
        )
        mask = (freq_grid >= f_s) & (freq_grid < f_s + f_w)
        out = jnp.where(mask[:, None, :], 0.0, out)

    for _ in range(num_time_masks):
        rng, k_w, k_s = jax.random.split(rng, 3)
        max_t_w = jnp.minimum(
            time_mask_param,
            jnp.maximum(
                1, (feat_lengths * max_time_mask_ratio).astype(jnp.int32)
            ),
        )[:, None]
        t_w = (jax.random.uniform(k_w, (batch, 1)) * (max_t_w + 1)).astype(
            jnp.int32
        )
        max_start = jnp.maximum(1, feat_lengths[:, None] - t_w)
        t_s = (jax.random.uniform(k_s, (batch, 1)) * max_start).astype(
            jnp.int32
        )
        mask = (time_grid >= t_s) & (time_grid < t_s + t_w)
        out = jnp.where(mask[:, :, None], 0.0, out)

    valid_t = time_grid < feat_lengths[:, None]
    return jnp.where(valid_t[:, :, None], out, 0.0)


@dataclasses.dataclass(frozen=True)
class SpecAugment:
    """Configurable SpecAugment callable satisfying `FeatureAugment`."""

    freq_mask_param: int = 15
    num_freq_masks: int = 2
    time_mask_param: int = 35
    num_time_masks: int = 2
    max_time_mask_ratio: float = 0.15

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> Float[Array, "batch time feat"]:
        return spec_augment(
            feats,
            feat_lengths,
            rng,
            freq_mask_param=self.freq_mask_param,
            num_freq_masks=self.num_freq_masks,
            time_mask_param=self.time_mask_param,
            num_time_masks=self.num_time_masks,
            max_time_mask_ratio=self.max_time_mask_ratio,
        )


@dataclasses.dataclass(frozen=True)
class IdentityFeatureAugment:
    """No-op feature augmentation satisfying `FeatureAugment`."""

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        rng: PRNGKeyArray,
    ) -> Float[Array, "batch time feat"]:
        del rng
        valid_t = jnp.arange(feats.shape[1])[None, :] < feat_lengths[:, None]
        return jnp.where(valid_t[:, :, None], feats, 0.0)
