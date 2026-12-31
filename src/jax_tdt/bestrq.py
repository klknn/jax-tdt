"""BEST-RQ (BERT-based Speech pre-Training with Random-Projection Quantizer).

Implements Chiu et al. (ICML 2022) / Lingvo-Praxis style self-supervised pretraining
for our composed `SpeechEncoder` (both streaming causal and bidirectional
Conformer/Transformer backbones):

- Frozen Xavier-uniform random projection matrix + L2-normalized standard-normal codebook(s).
- Input frame stacking matched to `subsampling_factor` (e.g. 8x -> 8*80 = 640 dim).
- Span masking on raw Log-Mel frames replaced with Gaussian noise `N(0, 0.1)`.
- Masked cross-entropy loss computed strictly over fully masked valid subsampled frames
  (zero target leakage across Conv2D subsampling, compatible with both causal & offline encoders).
"""

from __future__ import annotations

import dataclasses

import flax.linen as nn
import jax
from jax import typing as jax_typing
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
import typeguard

from jax_tdt import protocols


@dataclasses.dataclass(frozen=True)
class BestRQConfig:
    """Configuration for BEST-RQ random-projection quantizer and masking."""

    num_codebooks: int = 1
    codebook_size: int = 8192
    codebook_dim: int = 16
    mask_prob: float = 0.015
    mask_length: int = (
        40  # raw 10ms frames (= 400ms span; p=0.015, L=40 -> ~45% masked)
    )
    noise_std: float = 0.1
    subsampling_factor: int = 8
    input_feat_dim: int = 80


@dataclasses.dataclass(frozen=True)
class RandomProjectionQuantizer:
    """Frozen random-projection quantizer (Chiu et al., 2022).

    Parameters are created once from a PRNG seed and never updated by gradients.
    """

    proj_matrix: Float[Array, "codebooks stack_dim cb_dim"]
    codebook: Float[Array, "codebooks cb_size cb_dim"]

    @classmethod
    def create(
        cls,
        rng: PRNGKeyArray,
        *,
        input_dim: int,
        codebook_dim: int = 16,
        codebook_size: int = 8192,
        num_codebooks: int = 1,
    ) -> RandomProjectionQuantizer:
        """Initialize frozen Xavier-uniform projection and L2-normalized N(0, 1) codebook."""
        k_proj, k_cb = jax.random.split(rng)
        limit = (6.0 / float(input_dim + codebook_dim)) ** 0.5
        proj_matrix = jax.random.uniform(
            k_proj,
            shape=(num_codebooks, input_dim, codebook_dim),
            minval=-limit,
            maxval=limit,
            dtype=jnp.float32,
        )
        raw_cb = jax.random.normal(
            k_cb,
            shape=(num_codebooks, codebook_size, codebook_dim),
            dtype=jnp.float32,
        )
        cb_norm = jnp.linalg.norm(raw_cb, axis=-1, keepdims=True)
        codebook = raw_cb / jnp.maximum(cb_norm, 1e-8)
        return cls(proj_matrix=proj_matrix, codebook=codebook)

    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def quantize(
        self,
        feats: Float[Array, "batch time feat"],
        stride: int,
        causal: bool = False,
    ) -> Int[Array, "batch codebooks sub_time"]:
        """Stack `stride` consecutive raw frames and return nearest codebook indices.

        When `causal=True`, left-pads by `stride - 1` frames so subsampled frame `s`
        stacks raw frames `[s*stride - (stride - 1) .. s*stride]` (aligned with the causal
        Conv2D frontend's anchor at `s*stride`, avoiding future-frame target leakage).
        """
        batch, raw_t, feat_dim = feats.shape
        sub_t = raw_t // stride
        if causal and stride > 1:
            padded = jnp.pad(
                feats.astype(jnp.float32), ((0, 0), (stride - 1, 0), (0, 0))
            )
            trimmed = padded[:, : sub_t * stride, :]
        else:
            trimmed = feats[:, : sub_t * stride, :].astype(jnp.float32)
        stacked = trimmed.reshape((batch, sub_t, stride * feat_dim))

        # Project and L2-normalize (unit-norm Euclidean argmin == cosine argmax)
        proj = jnp.einsum("bti,cid->bctd", stacked, self.proj_matrix)
        proj_norm = proj / jnp.maximum(
            jnp.linalg.norm(proj, axis=-1, keepdims=True), 1e-8
        )
        sim = jnp.einsum("bctd,ckd->bctk", proj_norm, self.codebook)
        return jax.lax.stop_gradient(jnp.argmax(sim, axis=-1).astype(jnp.int32))


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def apply_bestrq_mask(
    feats: Float[Array, "batch time feat"],
    feat_lengths: Int[Array, "batch"],
    rng: PRNGKeyArray,
    *,
    mask_prob: float = 0.015,
    mask_length: int = 40,
    noise_std: float = 0.1,
    stride: int = 8,
    causal: bool = False,
) -> tuple[
    Float[Array, "batch time feat"],
    Bool[Array, "batch sub_time"],
]:
    """Apply BEST-RQ span masking on raw Log-Mel frames with Gaussian noise replacement.

    Returns:
        masked_feats: Input features with masked valid frames replaced by `N(0, noise_std)`.
        masked_sub: Boolean mask `(batch, time // stride)` that is `True` only for
            valid subsampled frames whose entire `stride`-frame raw block was masked.
    """
    batch, raw_t, feat_dim = feats.shape
    k_start, k_noise = jax.random.split(rng)

    valid_raw = jnp.arange(raw_t)[None, :] < feat_lengths[:, None]  # (B, T)
    starts = (
        jax.random.uniform(k_start, (batch, raw_t)) < mask_prob
    ) & valid_raw

    # Expand each sampled start forward by `mask_length` frames via prefix sums
    starts_i = starts.astype(jnp.int32)
    csum = jnp.cumsum(starts_i, axis=1)
    shifted = (
        jnp.concatenate(
            [
                jnp.zeros((batch, min(mask_length, raw_t)), dtype=jnp.int32),
                csum[:, :-mask_length],
            ],
            axis=1,
        )
        if mask_length < raw_t
        else jnp.zeros_like(csum)
    )
    raw_mask = ((csum - shifted) > 0) & valid_raw  # (B, T)

    noise = jax.random.normal(
        k_noise, (batch, raw_t, feat_dim), dtype=feats.dtype
    ) * jnp.asarray(noise_std, dtype=feats.dtype)
    masked_feats = jnp.where(raw_mask[:, :, None], noise, feats)
    # Keep padded tail strictly zero
    masked_feats = jnp.where(
        valid_raw[:, :, None], masked_feats, jnp.asarray(0.0, dtype=feats.dtype)
    )

    sub_t = raw_t // stride
    if causal and stride > 1:
        padded_mask = jnp.pad(
            raw_mask, ((0, 0), (stride - 1, 0)), constant_values=False
        )
        block_mask = padded_mask[:, : sub_t * stride].reshape(
            (batch, sub_t, stride)
        )
        valid_sub = (jnp.arange(sub_t)[None, :] * stride) < feat_lengths[
            :, None
        ]
    else:
        block_mask = raw_mask[:, : sub_t * stride].reshape(
            (batch, sub_t, stride)
        )
        valid_sub = (
            jnp.arange(sub_t)[None, :] * stride + stride
        ) <= feat_lengths[:, None]
    masked_sub = jnp.all(block_mask, axis=-1) & valid_sub
    return masked_feats, masked_sub


class BestRQModel(nn.Module):
    """Encoder + lightweight multi-codebook classification head for BEST-RQ pretraining."""

    encoder: protocols.Encoder
    num_codebooks: int = 1
    codebook_size: int = 8192
    dtype: jax_typing.DTypeLike = jnp.float32

    @nn.compact
    @jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
    def __call__(
        self,
        feats: Float[Array, "batch time feat"],
        feat_lengths: Int[Array, "batch"],
        deterministic: bool = True,
    ) -> tuple[
        Float[Array, "batch codebooks sub_time cb_size"], Int[Array, "batch"]
    ]:
        enc_out, enc_lengths = self.encoder(
            feats, feat_lengths, deterministic=deterministic
        )
        batch, sub_t, _ = enc_out.shape
        logits = nn.Dense(
            self.num_codebooks * self.codebook_size,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="codebook_head",
        )(enc_out)
        logits = logits.reshape(
            (batch, sub_t, self.num_codebooks, self.codebook_size)
        )
        return jnp.swapaxes(logits, 1, 2), enc_lengths


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def bestrq_loss(
    logits: Float[Array, "batch codebooks sub_time cb_size"],
    targets: Int[Array, "batch codebooks sub_time"],
    masked_sub: Bool[Array, "batch sub_time"],
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """Compute masked cross-entropy loss, masked accuracy, and masked frame fraction."""
    logits_f32 = logits.astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
    target_lp = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[
        ..., 0
    ]  # (B, C, T)
    nll = -target_lp

    mask_f = masked_sub[:, None, :].astype(jnp.float32)  # (B, 1, T)
    denom = jnp.maximum(jnp.sum(mask_f) * float(logits.shape[1]), 1.0)
    loss = jnp.sum(nll * mask_f) / denom

    preds = jnp.argmax(logits_f32, axis=-1)
    correct = (preds == targets).astype(jnp.float32) * mask_f
    acc = jnp.sum(correct) / denom
    mask_frac = jnp.mean(masked_sub.astype(jnp.float32))
    return loss, acc, mask_frac
