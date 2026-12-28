"""Ridge regressions on expected sufficient statistics, for the CLDS M-step."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Floor on covariance eigenvalues, relative to unit-variance data.
MIN_VARIANCE = 1e-6
_CHUNK = 8192


@dataclass
class ExpectedRegression:
    """Expected sufficient statistics of ``target = W' (phi kron z) + noise``."""

    gram: np.ndarray  # E[(phi kron z)(phi kron z)']
    cross: np.ndarray  # E[(phi kron z) target']
    target: np.ndarray  # E[target target']
    count: int
    shape: tuple[int, int, int] = field(repr=False)

    def solve(self, noise: np.ndarray) -> np.ndarray:
        r"""Posterior-mode weights given the noise covariance.

        Solves the Sylvester equation ``G W + W S = H``.  Diagonalizing the
        symmetric ``G`` and ``S`` turns it into one division per element.
        """
        g_vals, g_vecs = np.linalg.eigh(self.gram)
        s_vals, s_vecs = np.linalg.eigh(noise)
        rotated = g_vecs.T @ self.cross @ s_vecs
        rotated /= np.maximum(g_vals, 0.0)[:, None] + s_vals
        return (g_vecs @ rotated @ s_vecs.T).reshape(self.shape)

    def residual_covariance(self, weights: np.ndarray, *, diagonal: bool = False) -> np.ndarray:
        """Noise covariance given the weights, with a small eigenvalue floor.

        Uses every term of the expected squared residual.  The shorter
        ``target - W' cross`` holds only for unpenalized weights.
        """
        W = weights.reshape(-1, self.shape[-1])
        fitted = W.T @ self.cross
        S = (self.target - fitted - fitted.T + W.T @ self.gram @ W) / self.count
        if diagonal:
            return np.diag(np.maximum(np.diag(S), MIN_VARIANCE))
        return _floor_covariance(S)


def _floor_covariance(S: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (S + S.T))
    S = (vectors * np.maximum(values, MIN_VARIANCE)) @ vectors.T
    return 0.5 * (S + S.T)


def with_constant(means: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Append a constant regressor to ``E[x]`` and ``E[xx']``."""
    n, dim = means.shape
    means_1 = np.hstack([means, np.ones((n, 1))])
    second_1 = means_1[:, :, None] * means_1[:, None, :]
    second_1[:, :dim, :dim] = second
    return means_1, second_1


def expected_gram(phi: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``sum_n (phi phi') kron E[z z']``, accumulated in chunks to bound memory."""
    n_basis, n_regressors = phi.shape[1], second.shape[1]
    total = np.zeros((n_basis**2, n_regressors**2))
    for start in range(0, len(phi), _CHUNK):
        p = phi[start : start + _CHUNK]
        outer = (p[:, :, None] * p[:, None, :]).reshape(len(p), -1)
        total += outer.T @ second[start : start + _CHUNK].reshape(len(p), -1)
    size = n_basis * n_regressors
    return (
        total.reshape(n_basis, n_basis, n_regressors, n_regressors)
        .transpose(0, 2, 1, 3)
        .reshape(size, size)
    )
