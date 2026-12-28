r"""Poisson observations for the CLDS: variational E-step and weight updates.

Counts follow :math:`y_{tn} \sim \mathrm{Poisson}(\exp(c_n^\top x_t + d_n))`.
The state posterior is no longer Gaussian, so it is approximated by the
Gaussian that maximizes a lower bound on the marginal likelihood.  At the
optimum that Gaussian equals the state prior times one Gaussian potential per
bin (Opper & Archambeau 2009), so each iteration is one pass of the smoother
used for Gaussian observations.  The bound is concave in the approximation
(Challis & Barber 2013), so the optimum is unique and EM never lowers it.

References
----------
- Opper M, Archambeau C (2009). *The variational Gaussian approximation
  revisited.* Neural Computation 21:786-792.
- Challis E, Barber D (2013). *Gaussian Kullback-Leibler approximate
  inference.* JMLR 14:2239-2286.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import gammaln

from nstat.extras.latents._regression import expected_gram
from nstat.extras.latents._tv_smoother import SmootherOutput

_MAX_PASSES = 50
_MAX_HALVINGS = 30
_TOLERANCE = 1e-9


def expected_log_rates(
    C: np.ndarray, d: np.ndarray, means: np.ndarray, covariances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the log rate and log of the mean rate, both ``(K, T, N)``."""
    linear = (C @ means[..., None])[..., 0] + d
    return linear, linear + 0.5 * np.sum((C @ covariances) * C, axis=-1)


def _potentials(
    C: np.ndarray, d: np.ndarray, y: np.ndarray, valid: np.ndarray,
    linear: np.ndarray, rate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian potentials ``(J, h)`` matching the likelihood around ``linear``."""
    rate = rate * valid[..., None]
    weighted = C * rate[..., None]
    J = np.swapaxes(C, -1, -2) @ weighted
    target = (y - rate) * valid[..., None] + rate * (linear - d)
    h = (np.swapaxes(C, -1, -2) @ target[..., None])[..., 0]
    return 0.5 * (J + np.swapaxes(J, -1, -2)), h


def poisson_e_step(
    smoother: Callable[[np.ndarray, np.ndarray], SmootherOutput],
    C: np.ndarray,
    d: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    start: SmootherOutput | None = None,
) -> tuple[SmootherOutput, np.ndarray]:
    """Best Gaussian approximation to the state posterior.

    Parameters
    ----------
    smoother : callable
        Maps potentials ``(J, h)`` to smoothed moments under the state prior.
    C, d : ndarray
        Emissions, broadcastable to ``(K, T, N, D)`` and ``(K, T, N)``.
    y : (K, T, N) ndarray
    valid : (K, T) bool ndarray
    start : SmootherOutput, optional
        Moments from a previous iteration.

    Returns
    -------
    smoothed : SmootherOutput
    bound : (K,) ndarray
        Lower bound on the marginal log-likelihood of each trial.
    """
    log_factorial = np.sum(gammaln(y + 1.0) * valid[..., None], axis=(1, 2))

    def evaluate(J, h):
        out = smoother(J, h)
        linear, log_rate = expected_log_rates(C, d, out.means, out.covariances)
        with np.errstate(over="ignore", invalid="ignore"):
            rate = np.exp(log_rate)
            likelihood = np.sum((y * linear - rate) * valid[..., None], axis=(1, 2))
        second = out.covariances + out.means[..., :, None] * out.means[..., None, :]
        potential = np.sum(h * out.means, axis=(1, 2)) - 0.5 * np.sum(
            J * second, axis=(1, 2, 3)
        )
        bound = likelihood - log_factorial - potential + out.log_normalizer
        return out, linear, rate, np.where(np.isfinite(bound), bound, -np.inf)

    # The usual starting point for a Poisson GLM: rates equal to the counts.
    from_counts = _potentials(C, d, y, valid, np.log(y + 0.5), y + 0.5)
    J, h = from_counts
    if start is not None:
        linear, log_rate = expected_log_rates(C, d, start.means, start.covariances)
        J, h = _potentials(C, d, y, valid, linear, np.exp(np.minimum(log_rate, 50.0)))
    out, linear, rate, bound = evaluate(J, h)
    if start is not None and not np.all(np.isfinite(bound)):
        J, h = from_counts
        out, linear, rate, bound = evaluate(J, h)

    for _ in range(_MAX_PASSES):
        J_next, h_next = _potentials(C, d, y, valid, linear, rate)
        step = np.ones(len(y))
        for _ in range(_MAX_HALVINGS):
            J_try = J + step[:, None, None, None] * (J_next - J)
            h_try = h + step[:, None, None] * (h_next - h)
            candidate = evaluate(J_try, h_try)
            worse = candidate[3] < bound - _TOLERANCE * np.abs(bound)
            if not worse.any():
                break
            step = np.where(worse, 0.5 * step, step)
        else:
            # No improvement along this direction: leave those trials alone.
            step = np.where(worse, 0.0, step)
            J_try = J + step[:, None, None, None] * (J_next - J)
            h_try = h + step[:, None, None] * (h_next - h)
            candidate = evaluate(J_try, h_try)
        change = candidate[3] - bound
        J, h = J_try, h_try
        out, linear, rate, bound = candidate
        if np.all(np.abs(change) <= _TOLERANCE * np.abs(bound)):
            break
    return out, bound


def update_poisson_weights(
    weights: np.ndarray,
    baseline: np.ndarray,
    phi: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    y: np.ndarray,
    *,
    offset: bool,
    max_newton: int = 10,
) -> np.ndarray:
    r"""Raise the expected log posterior of the emission weights.

    Newton's method with step halving, one channel at a time.  The objective,
    :math:`\sum_t y_t \bar\eta_t - \exp(\bar\eta_t + v_t / 2) - \|w\|^2 / 2`
    with :math:`\bar\eta` and :math:`v` the mean and variance of the log rate,
    is concave.

    Parameters
    ----------
    weights : (L, D or D + 1, N) ndarray
    baseline : (N,) ndarray
        Fixed part of the log rate.
    phi : (n, L) ndarray
    means, covariances : ndarray
        State moments at the same ``n`` bins.
    y : (n, N) ndarray
    offset : bool
        Whether the last regressor is the constant.
    """
    n_bins, dim = means.shape
    n_regressors = dim + int(offset)
    z = np.hstack([means, np.ones((n_bins, 1))]) if offset else means
    cov = np.zeros((n_bins, n_regressors, n_regressors))
    cov[:, :dim, :dim] = covariances
    size = phi.shape[1] * n_regressors
    # sum_t y_t (phi_t kron z_t), fixed throughout.
    evidence = np.einsum("ta,ti,tn->ain", phi, z, y, optimize=True)

    def terms(w, channel):
        c = phi @ w
        spread = (cov @ c[..., None])[..., 0]
        with np.errstate(over="ignore"):
            rate = np.exp(baseline[channel] + np.sum(c * (z + 0.5 * spread), axis=1))
        value = np.sum(evidence[..., channel] * w) - rate.sum() - 0.5 * np.sum(w**2)
        return value, rate, z + spread

    updated = weights.copy()
    for channel in range(y.shape[1]):
        w = updated[..., channel]
        value, rate, direction = terms(w, channel)
        for _ in range(max_newton):
            gradient = evidence[..., channel] - phi.T @ (rate[:, None] * direction) - w
            second = direction[:, :, None] * direction[:, None, :] + cov
            hessian = expected_gram(phi, rate[:, None, None] * second) + np.eye(size)
            step = np.linalg.solve(hessian, gradient.ravel()).reshape(w.shape)
            decrement = float(np.sum(step * gradient))
            if decrement <= 1e-10 * max(1.0, abs(value)):
                break
            scale = 1.0
            for _ in range(_MAX_HALVINGS):
                candidate = terms(w + scale * step, channel)
                if candidate[0] >= value + 1e-4 * scale * decrement:
                    break
                scale *= 0.5
            else:
                break
            w = w + scale * step
            value, rate, direction = candidate
        updated[..., channel] = w
    return updated
