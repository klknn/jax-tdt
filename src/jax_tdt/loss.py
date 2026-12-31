"""Token-and-Duration Transducer (TDT) loss with exact forward-backward VJP.

Implements the Token-and-Duration Transducer objective from:
    Xu et al., "Efficient Sequence Transduction by Jointly Predicting Tokens
    and Durations" (ICML 2023, arXiv:2304.06795).

Key features:
- Independently normalized token and duration log-probabilities.
- Disallows blank transitions with duration d = 0 (prevents self-loops).
- Exact O(T * log U) parallel forward (alpha) and backward (beta) passes via
  jax.lax.scan over time and jax.lax.associative_scan for d = 0 transitions.
- Closed-form custom VJP for token and duration logits with numerical stability,
  supporting logit under-normalization (sigma) and FastEmit (fastemit_lambda).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import jaxtyping
from jaxtyping import Array, Float, Int
import typeguard

_NEG_INF = -jnp.inf


def _safe_logaddexp(x: Array, y: Array) -> Array:
    """Numerically stable logaddexp returning -inf when both inputs are -inf."""
    m = jnp.maximum(x, y)
    both_neginf = jnp.isneginf(m)
    safe_m = jnp.where(both_neginf, 0.0, m)
    safe_x = jnp.where(both_neginf, 0.0, x)
    safe_y = jnp.where(both_neginf, 0.0, y)
    return jnp.where(
        both_neginf,
        _NEG_INF,
        safe_m + jnp.log1p(jnp.exp(-jnp.abs(safe_x - safe_y))),
    )


def _log_semiring_affine_scan(
    weights: Float[Array, "target"],
    bias: Float[Array, "target_plus_1"],
) -> Float[Array, "target_plus_1"]:
    """Solve y[0] = bias[0], y[u] = logaddexp(bias[u], y[u-1] + weights[u-1]).

    Uses jax.lax.associative_scan in O(log U) parallel depth.
    """
    a_elems = jnp.concatenate(
        [jnp.array([_NEG_INF], dtype=bias.dtype), weights], axis=0
    )
    b_elems = bias

    def combine(
        prev: tuple[Array, Array],
        curr: tuple[Array, Array],
    ) -> tuple[Array, Array]:
        a1, b1 = prev
        a2, b2 = curr
        return a1 + a2, _safe_logaddexp(a2 + b1, b2)

    _, out = jax.lax.associative_scan(combine, (a_elems, b_elems), axis=0)
    return out


def _log_semiring_affine_scan_reverse(
    weights: Float[Array, "target"],
    bias: Float[Array, "target_plus_1"],
) -> Float[Array, "target_plus_1"]:
    """Solve y[U] = bias[U], y[u] = logaddexp(bias[u], weights[u] + y[u+1])."""
    rev_weights = weights[::-1]
    rev_bias = bias[::-1]
    rev_out = _log_semiring_affine_scan(rev_weights, rev_bias)
    return rev_out[::-1]


def _tdt_forward_single(
    log_p_blank: Float[Array, "time target_plus_1"],
    log_p_emit: Float[Array, "time target_plus_1"],
    log_p_dur: Float[Array, "time target_plus_1 num_durations"],
    input_len: Int[Array, ""],
    target_len: Int[Array, ""],
    durations: tuple[int, ...],
) -> tuple[Float[Array, "time target_plus_1"], Float[Array, ""]]:
    """Compute forward variables alpha[t, u] and terminal log-prob log_z for one sample."""
    t_max, u_plus_1 = log_p_blank.shape
    dtype = log_p_blank.dtype
    d_max = max(durations)
    zero_idx = durations.index(0)
    pos_durations = tuple((k, d) for k, d in enumerate(durations) if d > 0)

    # future[i] holds log-sum of incoming d>0 transitions arriving at current_t + i
    init_future = jnp.full((d_max, u_plus_1), _NEG_INF, dtype=dtype)
    init_future = init_future.at[0, 0].set(0.0)

    def scan_body(
        future: Array,
        inputs: tuple[Array, Array, Array],
    ) -> tuple[Array, tuple[Array, Array]]:
        lpb_t, lpe_t, lpd_t = inputs  # (U+1,), (U+1,), (U+1, K)
        alpha_in_t = future[0]  # (U+1,)

        # Apply d = 0 non-blank vertical transitions along u
        w0 = lpe_t[:-1] + lpd_t[:-1, zero_idx]  # (U,)
        alpha_t = _log_semiring_affine_scan(w0, alpha_in_t)  # (U+1,)

        # Shift future buffer forward by 1 frame
        next_future = jnp.concatenate(
            [future[1:], jnp.full((1, u_plus_1), _NEG_INF, dtype=dtype)],
            axis=0,
        )

        # Push d > 0 transitions into next_future[d - 1]
        for k, d in pos_durations:
            slot = d - 1
            blank_contrib = alpha_t + lpb_t + lpd_t[:, k]  # (U+1,)
            emit_contrib = jnp.concatenate(
                [
                    jnp.array([_NEG_INF], dtype=dtype),
                    alpha_t[:-1] + lpe_t[:-1] + lpd_t[:-1, k],
                ],
                axis=0,
            )  # (U+1,)
            total_contrib = _safe_logaddexp(blank_contrib, emit_contrib)
            next_future = next_future.at[slot].set(
                _safe_logaddexp(next_future[slot], total_contrib)
            )

        return next_future, (alpha_in_t, alpha_t)

    final_future, (alpha_in_seq, alpha) = jax.lax.scan(
        scan_body,
        init_future,
        (log_p_blank, log_p_emit, log_p_dur),
    )

    # alpha_in_all has shape (T + 1, U + 1); entry [T_b, U_b] is exact log P_TDT(y | x)
    alpha_in_all = jnp.concatenate([alpha_in_seq, final_future[0:1]], axis=0)
    log_z = alpha_in_all[input_len, target_len]
    return alpha, log_z


def _tdt_backward_single(
    log_p_blank: Float[Array, "time target_plus_1"],
    log_p_emit: Float[Array, "time target_plus_1"],
    log_p_dur: Float[Array, "time target_plus_1 num_durations"],
    input_len: Int[Array, ""],
    target_len: Int[Array, ""],
    durations: tuple[int, ...],
) -> Float[Array, "time_plus_1 target_plus_1"]:
    """Compute backward variables beta[t, u] for t in [0, T] (shape (T+1, U+1))."""
    t_max, u_plus_1 = log_p_blank.shape
    dtype = log_p_blank.dtype
    d_max = max(durations)
    zero_idx = durations.index(0)
    pos_durations = tuple((k, d) for k, d in enumerate(durations) if d > 0)

    u_grid = jnp.arange(u_plus_1)
    terminal_row = jnp.where(
        u_grid == target_len, jnp.array(0.0, dtype=dtype), _NEG_INF
    )
    neginf_row = jnp.full((u_plus_1,), _NEG_INF, dtype=dtype)

    # beta_T is terminal_row if input_len == t_max else -inf
    beta_t_end = jnp.where(input_len == t_max, terminal_row, neginf_row)

    # next_beta[d - 1] holds beta[t + d, :]
    init_next_beta = jnp.full((d_max, u_plus_1), _NEG_INF, dtype=dtype)
    init_next_beta = init_next_beta.at[0].set(beta_t_end)

    t_indices = jnp.arange(t_max)

    def scan_body(
        next_beta: Array,
        inputs: tuple[Array, Array, Array, Array],
    ) -> tuple[Array, Array]:
        t_idx, lpb_t, lpe_t, lpd_t = inputs

        # Accumulate outgoing d > 0 transitions from (t, u)
        beta_out_t = neginf_row
        for k, d in pos_durations:
            future_beta = next_beta[d - 1]  # (U+1,)
            blank_term = lpb_t + lpd_t[:, k] + future_beta
            emit_term = jnp.concatenate(
                [
                    lpe_t[:-1] + lpd_t[:-1, k] + future_beta[1:],
                    jnp.array([_NEG_INF], dtype=dtype),
                ],
                axis=0,
            )
            beta_out_t = _safe_logaddexp(
                beta_out_t,
                _safe_logaddexp(blank_term, emit_term),
            )

        # Apply d = 0 non-blank vertical transitions in reverse along u
        w0 = lpe_t[:-1] + lpd_t[:-1, zero_idx]  # (U,)
        beta_active_t = _log_semiring_affine_scan_reverse(w0, beta_out_t)

        # Select active / terminal / beyond-end row depending on t_idx vs input_len
        beta_t = jnp.where(
            t_idx < input_len,
            beta_active_t,
            jnp.where(t_idx == input_len, terminal_row, neginf_row),
        )

        # Shift buffer for step t - 1
        prev_next_beta = jnp.concatenate(
            [beta_t[None, :], next_beta[:-1]], axis=0
        )
        return prev_next_beta, beta_t

    _, beta_seq = jax.lax.scan(
        scan_body,
        init_next_beta,
        (t_indices, log_p_blank, log_p_emit, log_p_dur),
        reverse=True,
    )

    # Concatenate beta[0..T-1] and beta[T] -> shape (T + 1, U + 1)
    return jnp.concatenate([beta_seq, beta_t_end[None, :]], axis=0)


def hat_token_log_probs(
    token_logits: Float[Array, "... vocab"],
    blank_id: int = 0,
) -> Float[Array, "... vocab"]:
    """Compute Hybrid Autoregressive Transducer (HAT) token log-probabilities.

    Factorizes the blank emission via a Bernoulli sigmoid and non-blank label
    emissions via an independent softmax (Variani et al., ICASSP 2020):
        log P(blank)      = log sigmoid(s[blank_id])
        log P(v != blank) = log sigmoid(-s[blank_id]) + log_softmax(s[v != blank])[v]
    """
    logits_f32 = token_logits.astype(jnp.float32)
    vocab_size = logits_f32.shape[-1]
    blank_logit = logits_f32[..., blank_id]
    log_b = jax.nn.log_sigmoid(blank_logit)
    log_not_b = jax.nn.log_sigmoid(-blank_logit)

    is_blank = jnp.arange(vocab_size) == blank_id
    non_blank_logits = jnp.where(is_blank, _NEG_INF, logits_f32)
    log_q = jax.nn.log_softmax(non_blank_logits, axis=-1)
    log_p_non_blank = log_not_b[..., None] + log_q
    return jnp.where(is_blank, log_b[..., None], log_p_non_blank)


def _prepare_sample_log_probs(
    token_logits: Float[Array, "time target_plus_1 vocab"],
    duration_logits: Float[Array, "time target_plus_1 num_durations"],
    targets: Int[Array, "target"],
    target_len: Int[Array, ""],
    blank_id: int,
    sigma: float,
    hat: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute normalized token/duration log-probs and extract blank/emit slices."""
    _, u_plus_1, _ = token_logits.shape

    if hat:
        log_p_tok = hat_token_log_probs(token_logits, blank_id=blank_id)
    else:
        log_p_tok = jax.nn.log_softmax(token_logits, axis=-1)
    log_p_tok_under = log_p_tok - sigma
    log_p_dur = jax.nn.log_softmax(duration_logits, axis=-1)

    log_p_blank = log_p_tok_under[:, :, blank_id]  # (T, U+1)

    # Gather target token log-probs at each u < U; pad last slot u = U with blank_id
    padded_targets = jnp.concatenate(
        [targets, jnp.array([blank_id], dtype=targets.dtype)],
        axis=0,
    )  # (U+1,)
    u_idx = jnp.arange(u_plus_1)
    gathered_emit = log_p_tok_under[:, u_idx, padded_targets]  # (T, U+1)

    valid_u_emit = (
        u_idx < target_len
    )  # (U+1,), False for u >= U_b (including u = U_max)
    log_p_emit = jnp.where(valid_u_emit[None, :], gathered_emit, _NEG_INF)

    return (
        log_p_tok,
        log_p_dur,
        log_p_blank,
        log_p_emit,
        padded_targets,
        valid_u_emit,
    )


def _tdt_loss_single_fwd(
    token_logits: Float[Array, "time target_plus_1 vocab"],
    duration_logits: Float[Array, "time target_plus_1 num_durations"],
    targets: Int[Array, "target"],
    input_len: Int[Array, ""],
    target_len: Int[Array, ""],
    durations: tuple[int, ...],
    blank_id: int,
    sigma: float,
    fastemit_lambda: float,
    hat: bool,
) -> tuple[Float[Array, ""], tuple[Array, ...]]:
    orig_dtype = token_logits.dtype
    tok_f32 = token_logits.astype(jnp.float32)
    dur_f32 = duration_logits.astype(jnp.float32)

    (
        log_p_tok,
        log_p_dur,
        log_p_blank,
        log_p_emit,
        padded_targets,
        valid_u_emit,
    ) = _prepare_sample_log_probs(
        tok_f32, dur_f32, targets, target_len, blank_id, sigma, hat=hat
    )
    log_not_b = jax.nn.log_sigmoid(-tok_f32[:, :, blank_id])
    alpha, log_z = _tdt_forward_single(
        log_p_blank, log_p_emit, log_p_dur, input_len, target_len, durations
    )
    loss = (-log_z).astype(orig_dtype)
    residuals = (
        log_p_tok,
        log_not_b,
        log_p_dur,
        log_p_blank,
        log_p_emit,
        padded_targets,
        valid_u_emit,
        input_len,
        target_len,
        alpha,
        log_z,
    )
    return loss, residuals


def _tdt_loss_single_bwd(
    durations: tuple[int, ...],
    blank_id: int,
    sigma: float,
    fastemit_lambda: float,
    hat: bool,
    residuals: tuple[Array, ...],
    grad_output: Array,
) -> tuple[Array, Array, None, None, None]:
    del sigma  # already baked into log_p_blank and log_p_emit
    (
        log_p_tok,
        log_not_b,
        log_p_dur,
        log_p_blank,
        log_p_emit,
        padded_targets,
        valid_u_emit,
        input_len,
        target_len,
        alpha,
        log_z,
    ) = residuals

    t_max, u_plus_1, vocab_size = log_p_tok.shape
    d_max = max(durations)

    beta_all = _tdt_backward_single(
        log_p_blank, log_p_emit, log_p_dur, input_len, target_len, durations
    )  # (T + 1, U + 1)

    # Pad beta_all along time with d_max trailing -inf slices so beta[t + d] is safe
    beta_pad_t = jnp.concatenate(
        [beta_all, jnp.full((d_max, u_plus_1), _NEG_INF, dtype=jnp.float32)],
        axis=0,
    )  # (T + 1 + d_max, U + 1)

    # Valid (t, u) states: 0 <= t < input_len and 0 <= u <= target_len
    valid_t = jnp.arange(t_max) < input_len  # (T,)
    valid_u = jnp.arange(u_plus_1) <= target_len  # (U+1,)
    valid_state = valid_t[:, None] & valid_u[None, :]  # (T, U+1)
    valid_emit_state = valid_t[:, None] & valid_u_emit[None, :]  # (T, U+1)

    def safe_exp_posterior(log_weight: Array, mask: Array) -> Array:
        # Guard against -inf - (-inf) and zero out invalid positions
        val = jnp.where(
            mask & jnp.isfinite(log_weight) & jnp.isfinite(log_z),
            log_weight - log_z,
            _NEG_INF,
        )
        return jnp.where(mask, jnp.exp(val), 0.0)

    g_blank_total = jnp.zeros((t_max, u_plus_1), dtype=jnp.float32)
    g_emit_total = jnp.zeros((t_max, u_plus_1), dtype=jnp.float32)
    g_dur_list = []

    emit_scale = 1.0 + fastemit_lambda

    for k, d in enumerate(durations):
        # beta[t + d, u] for t in 0..T-1
        beta_td = jax.lax.dynamic_slice(beta_pad_t, (d, 0), (t_max, u_plus_1))

        # Blank transition (only valid for d > 0)
        if d > 0:
            log_post_blank_d = (
                alpha + log_p_blank + log_p_dur[:, :, k] + beta_td
            )
            post_blank_d = safe_exp_posterior(log_post_blank_d, valid_state)
        else:
            post_blank_d = jnp.zeros((t_max, u_plus_1), dtype=jnp.float32)

        # Non-blank emit transition (valid for all d >= 0, u < target_len)
        beta_td_u1 = jnp.concatenate(
            [beta_td[:, 1:], jnp.full((t_max, 1), _NEG_INF, dtype=jnp.float32)],
            axis=1,
        )
        log_post_emit_d = alpha + log_p_emit + log_p_dur[:, :, k] + beta_td_u1
        post_emit_d = emit_scale * safe_exp_posterior(
            log_post_emit_d, valid_emit_state
        )

        g_blank_total = g_blank_total + post_blank_d
        g_emit_total = g_emit_total + post_emit_d
        g_dur_list.append(post_blank_d + post_emit_d)

    # Closed-form gradient wrt token logits
    total_mass = g_blank_total + g_emit_total  # (T, U+1)
    emit_one_hot = jax.nn.one_hot(
        padded_targets, vocab_size, dtype=jnp.float32
    )  # (U+1, V)

    if hat:
        # HAT factorization: blank uses sigmoid(s_b), non-blank uses softmax(s_{v!=b}).
        # Blank transitions send zero gradient to non-blank logits.
        b = jnp.exp(log_p_tok[:, :, blank_id])  # (T, U+1)
        is_blank = (jnp.arange(vocab_size) == blank_id)[None, None, :]
        q = jnp.where(is_blank, 0.0, jnp.exp(log_p_tok - log_not_b[:, :, None]))
        grad_tok = (
            q * g_emit_total[:, :, None]
            - g_emit_total[:, :, None] * emit_one_hot[None, :, :]
        )
        grad_tok = grad_tok.at[:, :, blank_id].set(
            b * total_mass - g_blank_total
        )
    else:
        # Standard softmax TDT (Eq. 14 / Eq. 17 in Xu et al. 2023)
        p_tok = jnp.exp(log_p_tok)  # (T, U+1, V)
        grad_tok = p_tok * total_mass[:, :, None]
        grad_tok = grad_tok.at[:, :, blank_id].add(-g_blank_total)
        grad_tok = (
            grad_tok - g_emit_total[:, :, None] * emit_one_hot[None, :, :]
        )
    grad_tok = jnp.where(valid_state[:, :, None], grad_tok, 0.0)

    # Closed-form gradient wrt duration logits
    g_dur = jnp.stack(g_dur_list, axis=-1)  # (T, U+1, K)
    p_dur = jnp.exp(log_p_dur)  # (T, U+1, K)
    grad_dur = p_dur * total_mass[:, :, None] - g_dur
    grad_dur = jnp.where(valid_state[:, :, None], grad_dur, 0.0)

    scale = grad_output.astype(jnp.float32)
    return (
        (grad_tok * scale).astype(grad_output.dtype),
        (grad_dur * scale).astype(grad_output.dtype),
        None,
        None,
        None,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9))
def _tdt_loss_single(
    token_logits: Float[Array, "time target_plus_1 vocab"],
    duration_logits: Float[Array, "time target_plus_1 num_durations"],
    targets: Int[Array, "target"],
    input_len: Int[Array, ""],
    target_len: Int[Array, ""],
    durations: tuple[int, ...],
    blank_id: int,
    sigma: float,
    fastemit_lambda: float,
    hat: bool,
) -> Float[Array, ""]:
    loss, _ = _tdt_loss_single_fwd(
        token_logits,
        duration_logits,
        targets,
        input_len,
        target_len,
        durations,
        blank_id,
        sigma,
        fastemit_lambda,
        hat,
    )
    return loss


_tdt_loss_single.defvjp(_tdt_loss_single_fwd, _tdt_loss_single_bwd)


def _validate_durations(durations: tuple[int, ...], num_durations: int) -> None:
    if len(durations) != num_durations:
        raise ValueError(
            f"len(durations)={len(durations)} does not match duration_logits.shape[-1]={num_durations}"
        )
    if 0 not in durations:
        raise ValueError(f"durations must include 0, got {durations}")
    if any(d < 0 for d in durations):
        raise ValueError(f"durations must be non-negative, got {durations}")
    if len(set(durations)) != len(durations):
        raise ValueError(f"durations must be unique, got {durations}")
    if max(durations) < 1:
        raise ValueError(
            f"durations must include at least one positive duration, got {durations}"
        )


@jaxtyping.jaxtyped(typechecker=typeguard.typechecked)
def tdt_loss(
    token_logits: Float[Array, "batch time target_plus_1 vocab"],
    duration_logits: Float[Array, "batch time target_plus_1 num_durations"],
    targets: Int[Array, "batch target"],
    input_lengths: Int[Array, "batch"],
    target_lengths: Int[Array, "batch"],
    durations: tuple[int, ...] = (0, 1, 2, 3, 4),
    blank_id: int = 0,
    sigma: float = 0.0,
    fastemit_lambda: float = 0.0,
    hat: bool = False,
) -> Float[Array, "batch"]:
    """Compute per-example Token-and-Duration Transducer negative log-likelihood.

    Args:
        token_logits: Pre-softmax token logits (including blank).
        duration_logits: Pre-softmax duration logits aligned with `durations`.
        targets: Target label sequences (non-blank token IDs, padded on the right).
        input_lengths: Valid encoder frame lengths per example (1 <= T_b <= time).
        target_lengths: Valid target lengths per example (0 <= U_b <= target).
        durations: Supported integer frame durations; must contain 0 and >= 1 positive value.
        blank_id: Index of the blank token in `vocab`.
        sigma: Logit under-normalization constant (Xu et al., Sec. 3.3). Encourages longer durations.
        fastemit_lambda: FastEmit gradient boost factor for non-blank emissions.
        hat: If True, use Hybrid Autoregressive Transducer (HAT) factorization
            (sigmoid for blank, independent softmax for non-blank labels).

    Returns:
        Per-example TDT negative log-likelihood loss of shape `(batch,)`.
    """
    _validate_durations(durations, duration_logits.shape[-1])
    if targets.shape[1] + 1 != token_logits.shape[2]:
        raise ValueError(
            f"Expected token_logits.shape[2] == targets.shape[1] + 1, "
            f"got {token_logits.shape[2]} vs {targets.shape[1]} + 1"
        )
    if not (0 <= blank_id < token_logits.shape[-1]):
        raise ValueError(
            f"blank_id={blank_id} out of range [0, {token_logits.shape[-1]})"
        )

    return jax.vmap(
        _tdt_loss_single,
        in_axes=(0, 0, 0, 0, 0, None, None, None, None, None),
    )(
        token_logits.astype(jnp.float32),
        duration_logits.astype(jnp.float32),
        targets,
        input_lengths,
        target_lengths,
        durations,
        blank_id,
        sigma,
        fastemit_lambda,
        hat,
    )
