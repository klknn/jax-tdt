"""Tests for exact TDT forward-backward loss, custom VJP, and jaxtyping checks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import pytest

from jax_tdt import loss


def _brute_force_tdt_nll(
    token_logits: np.ndarray,
    duration_logits: np.ndarray,
    targets: np.ndarray,
    input_len: int,
    target_len: int,
    durations: tuple[int, ...],
    blank_id: int = 0,
    sigma: float = 0.0,
    hat: bool = False,
) -> float:
    """Exact brute-force sum over all valid TDT paths from (0, 0) to (T, U)."""
    if hat:
        tok_lp = (
            np.asarray(
                loss.hat_token_log_probs(
                    jnp.asarray(token_logits), blank_id=blank_id
                ),
                dtype=np.float64,
            )
            - sigma
        )
    else:
        tok_lp = (
            np.asarray(
                jax.nn.log_softmax(token_logits, axis=-1), dtype=np.float64
            )
            - sigma
        )
    dur_lp = np.asarray(
        jax.nn.log_softmax(duration_logits, axis=-1), dtype=np.float64
    )

    memo: dict[tuple[int, int], float] = {}

    def dfs(t: int, u: int) -> float:
        if t == input_len and u == target_len:
            return 0.0
        if t >= input_len or u > target_len:
            return -np.inf
        key = (t, u)
        if key in memo:
            return memo[key]

        total = -np.inf
        for k, d in enumerate(durations):
            # Blank transition: strictly d > 0
            if d > 0 and t + d <= input_len:
                sub = dfs(t + d, u)
                if np.isfinite(sub):
                    total = float(
                        np.logaddexp(
                            total,
                            tok_lp[t, u, blank_id] + dur_lp[t, u, k] + sub,
                        )
                    )
            # Non-blank transition: any d >= 0 when u < target_len
            if u < target_len and t + d <= input_len:
                y_u = int(targets[u])
                sub = dfs(t + d, u + 1)
                if np.isfinite(sub):
                    total = float(
                        np.logaddexp(
                            total, tok_lp[t, u, y_u] + dur_lp[t, u, k] + sub
                        )
                    )

        memo[key] = total
        return total

    return -dfs(0, 0)


@pytest.mark.parametrize(
    "durations", [(0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4)]
)
@pytest.mark.parametrize("sigma", [0.0, 0.05])
def test_tdt_loss_matches_brute_force(
    durations: tuple[int, ...], sigma: float
) -> None:
    rng = np.random.default_rng(123 + len(durations) + int(sigma * 100))
    batch, t_max, u_max, vocab = 3, 5, 3, 6
    tok_logits = rng.normal(size=(batch, t_max, u_max + 1, vocab)).astype(
        np.float32
    )
    dur_logits = rng.normal(
        size=(batch, t_max, u_max + 1, len(durations))
    ).astype(np.float32)
    targets = rng.integers(1, vocab, size=(batch, u_max), dtype=np.int32)
    input_lens = np.array([5, 3, 4], dtype=np.int32)
    target_lens = np.array([3, 2, 0], dtype=np.int32)

    losses = np.asarray(
        loss.tdt_loss(
            jnp.asarray(tok_logits),
            jnp.asarray(dur_logits),
            jnp.asarray(targets),
            jnp.asarray(input_lens),
            jnp.asarray(target_lens),
            durations=durations,
            blank_id=0,
            sigma=sigma,
        )
    )

    for b in range(batch):
        expected = _brute_force_tdt_nll(
            tok_logits[b],
            dur_logits[b],
            targets[b],
            int(input_lens[b]),
            int(target_lens[b]),
            durations=durations,
            blank_id=0,
            sigma=sigma,
        )
        np.testing.assert_allclose(losses[b], expected, rtol=1e-5, atol=1e-5)


def test_forward_alpha_equals_backward_beta() -> None:
    rng = np.random.default_rng(7)
    t_max, u_max, vocab = 8, 4, 7
    durations = (0, 1, 2, 3, 4)
    tok_logits = jnp.asarray(
        rng.normal(size=(t_max, u_max + 1, vocab)).astype(np.float32)
    )
    dur_logits = jnp.asarray(
        rng.normal(size=(t_max, u_max + 1, len(durations))).astype(np.float32)
    )
    targets = jnp.asarray(rng.integers(1, vocab, size=(u_max,), dtype=np.int32))

    for t_len, u_len in [(8, 4), (5, 2), (3, 0), (1, 3)]:
        _, log_p_dur, log_p_blank, log_p_emit, _, _ = (
            loss._prepare_sample_log_probs(
                tok_logits,
                dur_logits,
                targets,
                jnp.int32(u_len),
                blank_id=0,
                sigma=0.02,
            )
        )
        _, log_z_fwd = loss._tdt_forward_single(
            log_p_blank,
            log_p_emit,
            log_p_dur,
            jnp.int32(t_len),
            jnp.int32(u_len),
            durations,
        )
        beta = loss._tdt_backward_single(
            log_p_blank,
            log_p_emit,
            log_p_dur,
            jnp.int32(t_len),
            jnp.int32(u_len),
            durations,
        )
        np.testing.assert_allclose(
            float(log_z_fwd), float(beta[0, 0]), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("sigma", [0.0, 0.05])
def test_tdt_custom_vjp_matches_finite_differences(sigma: float) -> None:
    rng = np.random.default_rng(99)
    batch, t_max, u_max, vocab = 2, 4, 2, 5
    durations = (0, 1, 2, 3)

    tok_logits = jnp.asarray(
        rng.normal(scale=0.5, size=(batch, t_max, u_max + 1, vocab)),
        dtype=jnp.float32,
    )
    dur_logits = jnp.asarray(
        rng.normal(scale=0.5, size=(batch, t_max, u_max + 1, len(durations))),
        dtype=jnp.float32,
    )
    targets = jnp.asarray(
        rng.integers(1, vocab, size=(batch, u_max)), dtype=jnp.int32
    )
    input_lens = jnp.asarray([4, 3], dtype=jnp.int32)
    target_lens = jnp.asarray([2, 1], dtype=jnp.int32)

    @jax.jit
    def loss_fn(tl: jax.Array, dl: jax.Array) -> jax.Array:
        return jnp.sum(
            loss.tdt_loss(
                tl,
                dl,
                targets,
                input_lens,
                target_lens,
                durations=durations,
                sigma=sigma,
            )
        )

    grad_tok, grad_dur = jax.grad(loss_fn, argnums=(0, 1))(
        tok_logits, dur_logits
    )
    assert jnp.all(jnp.isfinite(grad_tok))
    assert jnp.all(jnp.isfinite(grad_dur))

    # Verify padded slices have strictly zero gradients (example 1 has T=3, U=1)
    np.testing.assert_array_equal(np.asarray(grad_tok[1, 3:, :, :]), 0.0)
    np.testing.assert_array_equal(np.asarray(grad_tok[1, :, 2:, :]), 0.0)
    np.testing.assert_array_equal(np.asarray(grad_dur[1, 3:, :, :]), 0.0)
    np.testing.assert_array_equal(np.asarray(grad_dur[1, :, 2:, :]), 0.0)

    # Central finite difference check on every entry
    eps = 1e-3
    num_grad_tok = np.zeros_like(tok_logits)
    for idx in np.ndindex(tok_logits.shape):
        delta = np.zeros_like(tok_logits)
        delta[idx] = eps
        l_plus = float(loss_fn(tok_logits + delta, dur_logits))
        l_minus = float(loss_fn(tok_logits - delta, dur_logits))
        num_grad_tok[idx] = (l_plus - l_minus) / (2 * eps)

    num_grad_dur = np.zeros_like(dur_logits)
    for idx in np.ndindex(dur_logits.shape):
        delta = np.zeros_like(dur_logits)
        delta[idx] = eps
        l_plus = float(loss_fn(tok_logits, dur_logits + delta))
        l_minus = float(loss_fn(tok_logits, dur_logits - delta))
        num_grad_dur[idx] = (l_plus - l_minus) / (2 * eps)

    np.testing.assert_allclose(
        np.asarray(grad_tok), num_grad_tok, rtol=2e-3, atol=2e-3
    )
    np.testing.assert_allclose(
        np.asarray(grad_dur), num_grad_dur, rtol=2e-3, atol=2e-3
    )


def test_tdt_fastemit_gradient_finite() -> None:
    rng = np.random.default_rng(11)
    tok_logits = jnp.asarray(rng.normal(size=(2, 5, 4, 6)), dtype=jnp.float32)
    dur_logits = jnp.asarray(rng.normal(size=(2, 5, 4, 5)), dtype=jnp.float32)
    targets = jnp.asarray([[1, 2, 3], [4, 5, 1]], dtype=jnp.int32)
    in_lens = jnp.asarray([5, 4], dtype=jnp.int32)
    tgt_lens = jnp.asarray([3, 2], dtype=jnp.int32)

    g0_tok, g0_dur = jax.grad(
        lambda tl, dl: jnp.mean(
            loss.tdt_loss(
                tl, dl, targets, in_lens, tgt_lens, fastemit_lambda=0.0
            )
        ),
        argnums=(0, 1),
    )(tok_logits, dur_logits)
    g1_tok, g1_dur = jax.grad(
        lambda tl, dl: jnp.mean(
            loss.tdt_loss(
                tl, dl, targets, in_lens, tgt_lens, fastemit_lambda=0.01
            )
        ),
        argnums=(0, 1),
    )(tok_logits, dur_logits)
    assert jnp.all(jnp.isfinite(g1_tok))
    assert jnp.all(jnp.isfinite(g1_dur))
    assert not jnp.allclose(g0_tok, g1_tok)


def test_tdt_loss_jaxtyping_dynamic_checks() -> None:
    tok_logits = jnp.zeros((2, 4, 3, 6), dtype=jnp.float32)
    dur_logits = jnp.zeros((2, 4, 3, 5), dtype=jnp.float32)
    targets = jnp.ones((2, 2), dtype=jnp.int32)
    in_lens = jnp.array([4, 4], dtype=jnp.int32)
    tgt_lens = jnp.array([2, 2], dtype=jnp.int32)

    # Wrong dtype: int32 token_logits should fail Float[...] check
    with pytest.raises(jaxtyping.TypeCheckError):
        loss.tdt_loss(
            tok_logits.astype(jnp.int32),  # type: ignore[arg-type]
            dur_logits,
            targets,
            in_lens,
            tgt_lens,
        )

    # Wrong dtype: float32 targets should fail Int[...] check
    with pytest.raises(jaxtyping.TypeCheckError):
        loss.tdt_loss(
            tok_logits,
            dur_logits,
            targets.astype(jnp.float32),  # type: ignore[arg-type]
            in_lens,
            tgt_lens,
        )

    # Mismatched batch dimension between tok_logits and dur_logits
    with pytest.raises(jaxtyping.TypeCheckError):
        loss.tdt_loss(
            tok_logits,
            jnp.zeros((3, 4, 3, 5), dtype=jnp.float32),
            targets,
            in_lens,
            tgt_lens,
        )


@pytest.mark.parametrize("durations", [(0, 1, 2), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("sigma", [0.0, 0.05])
@pytest.mark.parametrize("blank_id", [0, 2])
def test_hat_tdt_loss_matches_brute_force(
    durations: tuple[int, ...], sigma: float, blank_id: int
) -> None:
    rng = np.random.default_rng(
        777 + len(durations) + blank_id + int(sigma * 100)
    )
    batch, t_max, u_max, vocab = 3, 5, 3, 6
    tok_logits = rng.normal(size=(batch, t_max, u_max + 1, vocab)).astype(
        np.float32
    )
    dur_logits = rng.normal(
        size=(batch, t_max, u_max + 1, len(durations))
    ).astype(np.float32)
    non_blank_ids = [v for v in range(vocab) if v != blank_id]
    targets = rng.choice(non_blank_ids, size=(batch, u_max)).astype(np.int32)
    input_lens = np.array([5, 3, 4], dtype=np.int32)
    target_lens = np.array([3, 2, 0], dtype=np.int32)

    # Verify HAT token probabilities form a valid normalized distribution summing to 1
    hat_lp = np.asarray(
        loss.hat_token_log_probs(jnp.asarray(tok_logits), blank_id=blank_id)
    )
    np.testing.assert_allclose(
        np.sum(np.exp(hat_lp), axis=-1), 1.0, rtol=1e-5, atol=1e-5
    )

    losses = np.asarray(
        loss.tdt_loss(
            jnp.asarray(tok_logits),
            jnp.asarray(dur_logits),
            jnp.asarray(targets),
            jnp.asarray(input_lens),
            jnp.asarray(target_lens),
            durations=durations,
            blank_id=blank_id,
            sigma=sigma,
            hat=True,
        )
    )

    for b in range(batch):
        expected = _brute_force_tdt_nll(
            tok_logits[b],
            dur_logits[b],
            targets[b],
            int(input_lens[b]),
            int(target_lens[b]),
            durations=durations,
            blank_id=blank_id,
            sigma=sigma,
            hat=True,
        )
        np.testing.assert_allclose(losses[b], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sigma", [0.0, 0.05])
@pytest.mark.parametrize("blank_id", [0, 2])
def test_hat_tdt_custom_vjp_matches_finite_differences(
    sigma: float, blank_id: int
) -> None:
    rng = np.random.default_rng(1234 + blank_id)
    batch, t_max, u_max, vocab = 2, 4, 2, 5
    durations = (0, 1, 2, 3)

    tok_logits = jnp.asarray(
        rng.normal(scale=0.5, size=(batch, t_max, u_max + 1, vocab)),
        dtype=jnp.float32,
    )
    dur_logits = jnp.asarray(
        rng.normal(scale=0.5, size=(batch, t_max, u_max + 1, len(durations))),
        dtype=jnp.float32,
    )
    non_blank_ids = [v for v in range(vocab) if v != blank_id]
    targets = jnp.asarray(
        rng.choice(non_blank_ids, size=(batch, u_max)), dtype=jnp.int32
    )
    input_lens = jnp.asarray([4, 3], dtype=jnp.int32)
    target_lens = jnp.asarray([2, 1], dtype=jnp.int32)

    @jax.jit
    def loss_fn(tl: jax.Array, dl: jax.Array) -> jax.Array:
        return jnp.sum(
            loss.tdt_loss(
                tl,
                dl,
                targets,
                input_lens,
                target_lens,
                durations=durations,
                blank_id=blank_id,
                sigma=sigma,
                hat=True,
            )
        )

    grad_tok, grad_dur = jax.grad(loss_fn, argnums=(0, 1))(
        tok_logits, dur_logits
    )
    assert jnp.all(jnp.isfinite(grad_tok))
    assert jnp.all(jnp.isfinite(grad_dur))

    # HAT key property: at u == target_len (blank-only states), non-blank logits get zero gradient
    non_blank_mask = np.arange(vocab) != blank_id
    np.testing.assert_array_equal(
        np.asarray(grad_tok[0, :, 2, non_blank_mask]), 0.0
    )
    np.testing.assert_array_equal(
        np.asarray(grad_tok[1, :, 1, non_blank_mask]), 0.0
    )

    eps = 1e-3
    num_grad_tok = np.zeros_like(tok_logits)
    for idx in np.ndindex(tok_logits.shape):
        delta = np.zeros_like(tok_logits)
        delta[idx] = eps
        l_plus = float(loss_fn(tok_logits + delta, dur_logits))
        l_minus = float(loss_fn(tok_logits - delta, dur_logits))
        num_grad_tok[idx] = (l_plus - l_minus) / (2 * eps)

    num_grad_dur = np.zeros_like(dur_logits)
    for idx in np.ndindex(dur_logits.shape):
        delta = np.zeros_like(dur_logits)
        delta[idx] = eps
        l_plus = float(loss_fn(tok_logits, dur_logits + delta))
        l_minus = float(loss_fn(tok_logits, dur_logits - delta))
        num_grad_dur[idx] = (l_plus - l_minus) / (2 * eps)

    np.testing.assert_allclose(
        np.asarray(grad_tok), num_grad_tok, rtol=2e-3, atol=2e-3
    )
    np.testing.assert_allclose(
        np.asarray(grad_dur), num_grad_dur, rtol=2e-3, atol=2e-3
    )
