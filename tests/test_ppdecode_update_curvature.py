"""``PPDecode_update`` weights the curvature of the log-intensity by the spikes.

The observation term of the posterior covariance is the second derivative of
``dN * log(lambda) - lambda``, so ``evalJacobianLog`` counts only in bins with
a spike (Eden et al. 2004; MATLAB ``PPAF.m``: ``-dN(C,end)*evalJacobianLog``).
From v0.2.0 to v0.6.1 it counted in every bin.  The posterior was then far too narrow
for binomial intensities and for place fields, and the decoders that take CIF
objects lagged behind the stimulus.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from nstat.CIF import CIF
from nstat.decoding_algorithms import _compute_history_terms
from nstat.DecodingAlgorithms import DecodingAlgorithms
from nstat.History import History
from nstat.nspikeTrain import nspikeTrain

DT = 0.01
X_P = np.array([0.4, -0.3])
W_P = np.array([[0.05, 0.01], [0.01, 0.08]])
MU = np.array([-2.0, -1.0, -1.5])
BETA = np.array([[1.0, -0.5, 0.8], [0.3, 1.2, -0.7]])
DN = np.array([[0, 1, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 1, 0, 0]], dtype=float)
NO_SPIKE_BIN, SPIKE_BIN = 3, 4


def _posterior_covariance(information: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.linalg.inv(W_P) + information)


@pytest.mark.parametrize("fit_type", ["poisson", "binomial"])
@pytest.mark.parametrize("time_index", [NO_SPIKE_BIN, SPIKE_BIN])
def test_log_linear_update_equals_the_linear_update(fit_type: str, time_index: int) -> None:
    cifs = [CIF([MU[c], *BETA[:, c]], ["1", "x", "y"], ["x", "y"], fitType=fit_type) for c in range(3)]

    x_u, W_u, lam = DecodingAlgorithms.PPDecode_update(X_P, W_P, DN, cifs, DT, time_index)
    x_lin, W_lin, lam_lin = DecodingAlgorithms.PPDecode_updateLinear(
        X_P, W_P, DN, MU, BETA, fit_type, None, None, time_index
    )

    np.testing.assert_allclose(lam, lam_lin, rtol=1e-12)
    np.testing.assert_allclose(W_u, W_lin, rtol=1e-12)
    np.testing.assert_allclose(x_u, x_lin, rtol=1e-12)


@pytest.mark.parametrize("history_matrix_is_set", [False, True])
@pytest.mark.parametrize("time_index", [NO_SPIKE_BIN, SPIKE_BIN])
def test_update_with_spike_history_equals_the_linear_update(history_matrix_is_set: bool, time_index: int) -> None:
    windows = [0.0, DT, 2 * DT]
    gamma = np.array([[0.4, -0.6, 0.2], [0.1, 0.3, -0.5]])
    cifs = []
    for c in range(3):
        spikes = np.flatnonzero(DN[c]) * DT
        nst = nspikeTrain(spikes, minTime=0.0, maxTime=(DN.shape[1] - 1) * DT, makePlots=-1).resample(1.0 / DT)
        cifs.append(
            CIF(
                [MU[c], *BETA[:, c]],
                ["1", "x", "y"],
                ["x", "y"],
                fitType="binomial",
                histCoeffs=gamma[:, c],
                historyObj=History(windows),
                nst=nst if history_matrix_is_set else None,
            )
        )
        assert (cifs[-1].historyMat.size > 0) == history_matrix_is_set

    x_u, W_u, _ = DecodingAlgorithms.PPDecode_update(X_P, W_P, DN, cifs, DT, time_index)
    x_lin, W_lin, _ = DecodingAlgorithms.PPDecode_updateLinear(
        X_P, W_P, DN, MU, BETA, "binomial", gamma, _compute_history_terms(DN, DT, windows), time_index
    )

    np.testing.assert_allclose(W_u, W_lin, rtol=1e-12)
    np.testing.assert_allclose(x_u, x_lin, rtol=1e-12)


@pytest.mark.parametrize("spikes", [0.0, 1.0, 2.0])
def test_place_field_posterior_covariance(spikes: float) -> None:
    """Gaussian place field: ``log lambda`` has the constant curvature -1/width^2."""
    center, width, peak = np.array([0.1, 0.2]), 0.4, 0.3
    b = [np.log(peak) - center @ center / (2 * width**2), *(center / width**2), -0.5 / width**2, -0.5 / width**2]
    cif = CIF(b, ["1", "x", "y", "x^2", "y^2"], ["x", "y"], fitType="poisson")

    x_u, W_u, lam = DecodingAlgorithms.PPDecode_update(X_P, W_P, np.array([[spikes]]), cif, DT, 0)

    rate = peak * np.exp(-np.sum((X_P - center) ** 2) / (2 * width**2))
    slope = (center - X_P) / width**2
    curvature = -np.eye(2) / width**2
    expected = _posterior_covariance(rate * (np.outer(slope, slope) + curvature) - spikes * curvature)
    np.testing.assert_allclose(lam, [[rate]], rtol=1e-10)
    np.testing.assert_allclose(W_u, expected, rtol=1e-10)
    np.testing.assert_allclose(x_u, X_P + expected @ ((spikes - rate) * slope), rtol=1e-10)


def test_place_cell_decoder_reports_its_true_uncertainty() -> None:
    """The 95 % interval contains the animal about 95 % of the time (44 % before the fix)."""
    rng = np.random.default_rng(11)
    dt, num_steps, num_cells, width = 0.005, 1000, 30, 0.35
    Q = 2e-4 * np.eye(2)
    path = np.clip(np.cumsum(rng.multivariate_normal([0.0, 0.0], Q, num_steps), axis=0), -1.0, 1.0).T
    centers = rng.uniform(-1.0, 1.0, (num_cells, 2))
    peak = 25.0 * dt
    distance2 = np.sum((path[:, None, :] - centers.T[:, :, None]) ** 2, axis=0)
    dN = (rng.random((num_cells, num_steps)) < peak * np.exp(-distance2 / (2 * width**2))).astype(float)
    cifs = [
        CIF(
            [np.log(peak) - c @ c / (2 * width**2), *(c / width**2), -0.5 / width**2, -0.5 / width**2],
            ["1", "x", "y", "x^2", "y^2"],
            ["x", "y"],
            fitType="poisson",
        )
        for c in centers
    ]
    P0 = 1e-3 * np.eye(2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # every covariance is valid
        _, _, x_u, W_u, *_ = DecodingAlgorithms.PPDecodeFilter(np.eye(2), Q, P0, dN, cifs, dt, np.zeros(2), P0)

    half_width = 1.96 * np.sqrt(np.array([W_u[0, 0], W_u[1, 1]]))
    coverage = np.mean(np.abs(x_u - path) < half_width)
    assert 0.9 < coverage <= 1.0


def test_invalid_posterior_covariance_is_reported() -> None:
    """One silent cell at the centre of its field removes more information than the prior holds.

    MATLAB returns the same matrices without a message.
    """
    peak, width = 0.4, 0.15
    cif = CIF([np.log(peak), -0.5 / width**2], ["1", "x^2"], ["x"], fitType="poisson")
    dN, A, Q, P0 = np.zeros((1, 3)), np.eye(1), 0.04 * np.eye(1), np.zeros((1, 1))

    with pytest.warns(RuntimeWarning, match=r"PPDecodeFilter: .* not positive definite at 2 of 3 .*first at index 1"):
        _, W_p, _, W_u, *_ = DecodingAlgorithms.PPDecodeFilter(A, Q, P0, dN, [cif], DT, np.zeros(1), P0)
    np.testing.assert_allclose(1.0 / W_u, 1.0 / W_p[:, :, :3] - peak / width**2, rtol=1e-10)

    with pytest.warns(RuntimeWarning, match="PPHybridFilter, model 2: "):
        DecodingAlgorithms.PPHybridFilter(
            [A, A], [1e-6 * Q, Q], np.array([[0.9, 0.1], [0.1, 0.9]]), [0.5, 0.5], dN, [cif], DT, [np.zeros(1)] * 2, [P0] * 2
        )
