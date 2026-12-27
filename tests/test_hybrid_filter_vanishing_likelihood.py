"""The hybrid filters keep the previous model probabilities when every likelihood is zero.

The likelihood of a bin is a product over the cells.  It underflows when many
cells spike together that rarely do, for example on an artifact.  MATLAB
(``PPHF.m``) then keeps ``pNGivenS(:,k-1)`` and ``pSGivenN(:,k-1)``.  From
v0.5.0 to v0.6.1 the port kept its own zeros instead, and the state estimate
and the model probabilities were zero from that bin to the end.
"""
from __future__ import annotations

import numpy as np
import pytest

from nstat.cif import CIF
from nstat.DecodingAlgorithms import DecodingAlgorithms

DT = 0.001
ARTIFACT_BIN = 12
NUM_STEPS = 30
A = np.array([[1.0, 0.1], [0.0, 0.9]])
Q = [np.diag([1e-6, 1e-4]), np.diag([1e-6, 1e-2])]
P_IJ = np.array([[0.98, 0.02], [0.05, 0.95]])
MU0 = np.array([0.6, 0.4])
X0, PI0 = np.array([0.5, 0.2]), 1e-3 * np.eye(2)
# Four cells follow the state; twenty cells are almost silent (rate e^-40).
MU = np.concatenate([np.full(4, -1.0), np.full(20, -40.0)])
BETA = np.hstack([np.array([[1.0, -1.0, 0.5, -0.5], [0.4, 0.3, -0.8, 0.9]]), np.zeros((2, 20))])


def _spikes(artifact_bin: int | None) -> np.ndarray:
    dN = np.zeros((MU.size, NUM_STEPS))
    dN[np.arange(NUM_STEPS) % 4, np.arange(NUM_STEPS)] = 1.0
    if artifact_bin is not None:
        dN[:, artifact_bin] = 1.0
    return dN


def _decode(filter_name: str, dN: np.ndarray):
    start = ([X0, X0], [PI0, PI0])
    if filter_name == "PPHybridFilterLinear":
        return DecodingAlgorithms.PPHybridFilterLinear(
            [A, A], Q, P_IJ, MU0, dN, [MU, MU], [BETA, BETA], "poisson", DT, None, None, *start
        )
    cifs = [CIF([MU[c], *BETA[:, c]], ["1", "x", "v"], ["x", "v"], fitType="poisson") for c in range(MU.size)]
    return DecodingAlgorithms.PPHybridFilter([A, A], Q, P_IJ, MU0, dN, cifs, DT, *start)


@pytest.mark.parametrize("filter_name", ["PPHybridFilterLinear", "PPHybridFilter"])
def test_decoding_continues_after_the_likelihoods_vanish(filter_name: str) -> None:
    _, X, W, MU_u, _, _, pNGivenS = _decode(filter_name, _spikes(ARTIFACT_BIN))
    _, X_clean, _, MU_clean, *_ = _decode(filter_name, _spikes(None))
    k = ARTIFACT_BIN

    np.testing.assert_allclose(X[:, :k], X_clean[:, :k], rtol=1e-12)
    np.testing.assert_array_equal(pNGivenS[:, k], pNGivenS[:, k - 1])
    predicted = P_IJ.T @ MU_u[:, k - 1] * pNGivenS[:, k - 1]
    np.testing.assert_allclose(MU_u[:, k], predicted / predicted.sum(), rtol=1e-12)
    np.testing.assert_allclose(MU_u.sum(axis=0), 1.0, rtol=1e-12)
    # The filter recovers: at the end the result is close to the one without the artifact.
    np.testing.assert_allclose(MU_u[:, -1], MU_clean[:, -1], atol=0.05)
    assert np.all(np.linalg.eigvalsh(np.moveaxis(W, 2, 0)) > 0.0)


@pytest.mark.parametrize("filter_name", ["PPHybridFilterLinear", "PPHybridFilter"])
def test_first_bin_falls_back_to_equal_likelihoods(filter_name: str) -> None:
    _, _, _, MU_u, _, _, pNGivenS = _decode(filter_name, _spikes(0))

    np.testing.assert_array_equal(pNGivenS[:, 0], [0.5, 0.5])
    np.testing.assert_allclose(MU_u[:, 0], P_IJ.T @ MU0, rtol=1e-12)
    np.testing.assert_allclose(MU_u.sum(axis=0), 1.0, rtol=1e-12)


def test_model_probabilities_are_kept_when_only_an_excluded_model_fits() -> None:
    """Model 2 explains the spikes but has probability 0, so the product is zero."""
    dN = np.zeros((2, 5))
    dN[:, 3] = 1.0
    mu = [np.full(2, -400.0), np.full(2, -1.0)]
    beta = [np.zeros((2, 2))] * 2

    _, X, _, MU_u, _, _, pNGivenS = DecodingAlgorithms.PPHybridFilterLinear(
        [A, A], Q, np.eye(2), np.array([1.0, 0.0]), dN, mu, beta, "poisson", DT, None, None, [X0, X0], [PI0, PI0]
    )

    np.testing.assert_array_equal(pNGivenS[:, 3], [0.0, 1.0])
    np.testing.assert_array_equal(MU_u, np.tile([[1.0], [0.0]], 5))
    np.testing.assert_allclose(X[:, -1], np.linalg.matrix_power(A, 5) @ X0, rtol=1e-12)
