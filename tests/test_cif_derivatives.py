"""``CIF`` derivatives are right for every log-odds, also where ``exp`` under- or overflows.

The gradient and Hessian of ``log(lambda)`` were compiled from
``log(exp(eta) / (1 + exp(eta)))`` as it stands.  Far from a place field
``exp(eta)`` is zero, and they returned NaN.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from nstat.cif import CIF
from nstat.history import History

# log-intensity b0 + b.x + x'Mx of a place field in the unit square
B0, B, M = -4.8, np.array([15.4, 14.8]), np.array([[-30.8, 1.95], [1.95, -28.7]])
XNAMES = ["1", "x", "y", "x^2", "y^2", "x*y"]


def _closed_form(eta: float, grad: np.ndarray, hess: np.ndarray, fit_type: str) -> dict[str, np.ndarray]:
    outer = np.outer(grad, grad)
    if fit_type == "poisson":
        lam = np.exp(eta)
        return {"d": lam * grad, "dlog": grad, "h": lam * (hess + outer), "hlog": hess}
    p, q = expit(eta), expit(-eta)
    return {"d": p * q * grad, "dlog": q * grad, "h": p * q * (hess + (q - p) * outer), "hlog": q * hess - p * q * outer}


@pytest.mark.parametrize("fit_type", ["binomial", "poisson"])
@pytest.mark.parametrize(
    "position",
    [
        pytest.param((0.3, 0.3), id="in-field"),
        pytest.param((0.9, 0.1), id="edge-of-field"),
        pytest.param((-6.9, 6.5), id="far-away"),
    ],
)
def test_place_field_derivatives(fit_type: str, position: tuple[float, float]) -> None:
    cif = CIF([B0, *B, M[0, 0], M[1, 1], 2 * M[0, 1]], XNAMES, ["x", "y"], fitType=fit_type)
    x = np.array(position)
    want = _closed_form(B0 + B @ x + x @ M @ x, B + 2 * M @ x, 2 * M, fit_type)

    np.testing.assert_allclose(cif.evalGradient(x), want["d"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalGradientLog(x), want["dlog"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobian(x), want["h"], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobianLog(x), want["hlog"], rtol=1e-9)


@pytest.mark.parametrize("eta", [-900.0, -30.0, 0.5, 30.0, 900.0])
def test_binomial_derivatives_for_extreme_log_odds(eta: float) -> None:
    slope, gamma, history = np.array([2.0, -3.0]), np.array([0.4, -0.6]), np.array([1.0, 0.0])
    cif = CIF([eta, *slope], ["1", "x", "y"], ["x", "y"], fitType="binomial", histCoeffs=gamma, historyObj=History([0.0, 0.01, 0.02]))
    cif.historyMat = history[None, :]
    x = np.zeros(2)
    log_odds = eta + gamma @ history
    want = _closed_form(log_odds, slope, np.zeros((2, 2)), "binomial")
    want_gamma = _closed_form(log_odds, history, np.zeros((2, 2)), "binomial")

    np.testing.assert_allclose(cif.evalGradient(x, 0), want["d"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalGradientLog(x, 0), want["dlog"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobian(x, 0), want["h"], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobianLog(x, 0), want["hlog"], rtol=1e-9)
    np.testing.assert_allclose(cif.evalGradientLDGamma(x, 0, gamma=gamma), want_gamma["d"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalGradientLogLDGamma(x, 0, gamma=gamma), want_gamma["dlog"][None, :], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobianLDGamma(x, 0, gamma=gamma), want_gamma["h"], rtol=1e-9)
    np.testing.assert_allclose(cif.evalJacobianLogLDGamma(x, 0, gamma=gamma), want_gamma["hlog"], rtol=1e-9)
