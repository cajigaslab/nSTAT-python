"""``fit_poisson_glm`` starts where MATLAB's ``glmfit`` starts.

``glmfit`` begins with the means ``mu = y + 0.25`` (its ``startingVals``) and
the weighted least-squares fit that they give.  ``fit_poisson_glm`` began at
zero coefficients, which means ``mu = exp(offset)``.  With
``offset=log(bin_width)`` the first Newton step was then far too long, and
with a covariate of large range (the whisker velocity of paper Example 2) the
iterations diverged: ``converged=False``, no warning, a log-likelihood of -1e11.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nstat.analysis import _MATLAB_GLMFIT_POISSON_ETA_BOUND, Analysis
from nstat.glm import fit_poisson_glm

DT = 0.001
TRUE_COEFFICIENTS = np.array([3.0, 1.5, 0.02])


def _whisker_like_data() -> tuple[np.ndarray, np.ndarray]:
    """A 25 ms pulse every 125 ms and its velocity; spikes from a known rate."""
    rng = np.random.default_rng(0)
    phase = (np.arange(8000) * DT) % 0.125 - 0.03
    pulse = np.where(np.abs(phase) < 0.0125, np.clip(np.cos(2.0 * np.pi * phase / 0.05), 0.0, None), 0.0)
    x = np.column_stack([pulse, np.gradient(pulse, DT)])
    rate_hz = np.exp(TRUE_COEFFICIENTS[0] + x @ TRUE_COEFFICIENTS[1:])
    return x, (rng.random(rate_hz.size) < rate_hz * DT).astype(float)


def test_fit_with_a_bin_width_offset_converges() -> None:
    x, y = _whisker_like_data()
    offset = np.full(y.size, np.log(DT))
    fit = fit_poisson_glm(x, y, offset=offset)

    assert fit.converged
    assert fit.n_iter <= 15
    design = np.column_stack([np.ones(y.size), x])
    mu = fit.predict_rate(x, offset=offset)
    np.testing.assert_allclose(design.T @ (y - mu), 0.0, atol=1e-5)
    standard_error = np.sqrt(np.diag(np.linalg.inv(design.T @ (mu[:, None] * design))))
    z = (np.concatenate([[fit.intercept], fit.coefficients]) - TRUE_COEFFICIENTS) / standard_error
    assert np.max(np.abs(z)) < 3.0


def test_a_constant_offset_only_moves_the_intercept() -> None:
    x, y = _whisker_like_data()
    plain = fit_poisson_glm(x, y)
    shifted = fit_poisson_glm(x, y, offset=np.full(y.size, np.log(DT)))
    assert shifted.n_iter == plain.n_iter
    assert shifted.intercept == pytest.approx(plain.intercept - np.log(DT), abs=1e-9)
    np.testing.assert_allclose(shifted.coefficients, plain.coefficients, atol=1e-9)
    assert shifted.log_likelihood == pytest.approx(plain.log_likelihood, abs=1e-6)


def test_analysis_glmfit_finds_very_large_counts() -> None:
    """About 1e11 counts per bin: the linear predictor is above 20 everywhere."""
    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(400), rng.standard_normal(400)])
    b = np.array([25.3, 0.5])
    counts = rng.poisson(np.exp(design @ b)).astype(float)
    trial = SimpleNamespace(
        sampleRate=1.0,
        nspikeColl=SimpleNamespace(getNST=lambda i: SimpleNamespace(isSigRepBinary=lambda: False)),
        getDesignMatrix=lambda i: design,
        getSpikeVector=lambda i: counts,
        getCov=lambda i: SimpleNamespace(time=np.arange(400, dtype=float)),
    )
    result = Analysis.GLMFit(trial, 0, 0, "GLM", l2=0.0)
    rate = np.asarray(result.lambda_signal.data, dtype=float).reshape(-1)
    np.testing.assert_allclose(rate, np.exp(design @ b), rtol=1e-5)


def test_negative_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        fit_poisson_glm(np.zeros((3, 0)), [1.0, -1.0, 0.0])


def test_a_covariate_without_spikes_does_not_keep_the_fit_going() -> None:
    """Its coefficient goes to minus infinity; the others are those of the remaining bins."""
    x, y = _whisker_like_data()
    silent = np.arange(y.size) % 20 == 0
    y[silent] = 0.0
    options = {"l2": 0.0, "eta_bound": _MATLAB_GLMFIT_POISSON_ETA_BOUND}
    fit = fit_poisson_glm(np.column_stack([x, silent]), y, **options)
    rest = fit_poisson_glm(x[~silent], y[~silent], **options)

    assert fit.converged
    assert fit.n_iter < 60
    assert fit.coefficients[2] < -30.0
    np.testing.assert_allclose(fit.coefficients[:2], rest.coefficients, rtol=1e-9)
    assert fit.intercept == pytest.approx(rest.intercept, rel=1e-9)


def test_fit_converges_for_a_covariate_in_small_units() -> None:
    """Coefficients of a million never change by less than 1e-8 a step: rounding alone is more."""
    x, y = _whisker_like_data()
    fit = fit_poisson_glm(x, y, l2=0.0)
    small_units = fit_poisson_glm(x * 1e-6, y, l2=0.0)
    assert small_units.converged
    assert small_units.n_iter <= fit.n_iter
    np.testing.assert_allclose(small_units.coefficients * 1e-6, fit.coefficients, rtol=1e-7)
