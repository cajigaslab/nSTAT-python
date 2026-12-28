r"""Kalman smoother for time-varying linear dynamics, batched over trials.

Observations enter as Gaussian potentials on the state,
:math:`\exp(h_t^\top x_t - \tfrac12 x_t^\top J_t x_t)`, so the cost per step
depends on the state dimension and not on the number of observed channels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SmootherOutput:
    """Smoothed moments for ``K`` trials padded to ``T`` steps.

    Attributes
    ----------
    means : (K, T, D) ndarray
    covariances : (K, T, D, D) ndarray
    cross_covariances : (K, T-1, D, D) ndarray
        Entry ``[k, t]`` is ``Cov[x_{t+1}, x_t | y]``.
    log_normalizer : (K,) ndarray
        Log integral of the state prior times the observation potentials.
    """

    means: np.ndarray
    covariances: np.ndarray
    cross_covariances: np.ndarray
    log_normalizer: np.ndarray


def _transpose(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def _matvec(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (a @ x[..., None])[..., 0]


def smooth_time_varying(
    A: np.ndarray,
    b: np.ndarray,
    Q: np.ndarray,
    initial_mean: np.ndarray,
    initial_covariance: np.ndarray,
    J: np.ndarray,
    h: np.ndarray,
) -> SmootherOutput:
    """Filter and smooth ``x_{t+1} = A_t x_t + b_t + N(0, Q)``.

    Parameters
    ----------
    A : (K, T, D, D) ndarray
        ``A[:, t]`` maps the state at ``t`` to ``t + 1``; the last is unused.
    b : (K, T, D) ndarray
    Q, initial_covariance : (D, D) ndarray
        Positive definite.
    initial_mean : (K, D) ndarray
    J : (K, T, D, D) ndarray
        Positive semi-definite observation precisions.  Zero at steps with no
        observation, which is how padded steps are ignored.
    h : (K, T, D) ndarray
    """
    n_trials, n_steps, dim = h.shape
    eye = np.eye(dim)
    predicted_mean = np.empty((n_trials, n_steps, dim))
    predicted_cov = np.empty((n_trials, n_steps, dim, dim))
    mean = np.empty_like(predicted_mean)
    cov = np.empty_like(predicted_cov)
    log_normalizer = np.zeros(n_trials)

    predicted_mean[:, 0] = initial_mean
    predicted_cov[:, 0] = initial_covariance
    for t in range(n_steps):
        if t > 0:
            last = t - 1
            A_last = A[:, last]
            predicted_mean[:, t] = _matvec(A_last, mean[:, last]) + b[:, last]
            P = A_last @ cov[:, last] @ _transpose(A_last) + Q
            predicted_cov[:, t] = 0.5 * (P + _transpose(P))
        mu = predicted_mean[:, t]
        # With P = L L', the updated covariance is L (I + L'JL)^-1 L', which
        # stays symmetric positive definite whatever the size of J.
        L = np.linalg.cholesky(predicted_cov[:, t])
        inner_chol = np.linalg.cholesky(eye + _transpose(L) @ J[:, t] @ L)
        half = np.linalg.solve(inner_chol, _transpose(L))
        cov[:, t] = _transpose(half) @ half
        gradient = h[:, t] - _matvec(J[:, t], mu)
        mean[:, t] = mu + _matvec(cov[:, t], gradient)
        whitened = _matvec(half, gradient)
        log_normalizer += (
            np.sum(mu * (h[:, t] - 0.5 * _matvec(J[:, t], mu)), axis=-1)
            + 0.5 * np.sum(whitened**2, axis=-1)
            - np.sum(np.log(np.diagonal(inner_chol, axis1=-2, axis2=-1)), axis=-1)
        )

    cross = np.empty((n_trials, n_steps - 1, dim, dim))
    for t in range(n_steps - 2, -1, -1):
        gain = _transpose(np.linalg.solve(predicted_cov[:, t + 1], A[:, t] @ cov[:, t]))
        mean[:, t] += _matvec(gain, mean[:, t + 1] - predicted_mean[:, t + 1])
        residual = eye - gain @ A[:, t]
        P = residual @ cov[:, t] @ _transpose(residual) + gain @ (
            Q + cov[:, t + 1]
        ) @ _transpose(gain)
        cov[:, t] = 0.5 * (P + _transpose(P))
        cross[:, t] = cov[:, t + 1] @ _transpose(gain)
    return SmootherOutput(mean, cov, cross, log_normalizer)
