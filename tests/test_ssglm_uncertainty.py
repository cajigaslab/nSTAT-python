"""Standard errors, confidence bands and AIC of the state-space GLM.

References: the exact likelihood of ``test_ssglm_em_convergence`` (no spike
history), numerical derivatives of the log-likelihood that EM maximises (with
history), and normal quantiles.

Through v0.7.0

- the bands were drawn with the upper Cholesky factor of a covariance over
  trials: too wide in the first trials, too narrow in the last ones;
- ``estimateInfoMat`` had wrong powers of the state variance, and wrong second
  derivatives for binomial fits. The standard errors came out 3 to 30 times too
  small, and EM left the history coefficients of binomial fits at their start;
- ``ssglm`` reported a standard error of 1 for ``Q`` and the history
  coefficients, and an AIC that no other fit could be compared with.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_ssglm_em_convergence import DELTA, NO_HISTORY, START, K, R, _em, _exact_logll, _spikes

from nstat import DecodingAlgorithms, decoding_algorithms, nspikeTrain
from nstat.decoding_algorithms import _ssglm_observed_logll, _ssglm_squared_step_cov
from nstat.trial import SpikeTrainCollection

BIN = 0.001
WINDOWS = np.array([0.0, 1.0, 2.0, 3.0]) * BIN


def _trials_with_history(fitType: str, seed: int = 1):
    """30 trials of three 100 ms pulses; the cell fires less for 3 ms after a spike."""
    r, trials, width = 3, 30, 100
    rng = np.random.default_rng(seed)
    pulse = np.repeat(np.eye(r), width, axis=0)
    x0 = np.log([0.05, 0.08, 0.04])
    states = x0 + np.cumsum(0.25 * rng.standard_normal((trials, r)), axis=0)
    dN = np.zeros((trials, r * width))
    for k, n in np.ndindex(dN.shape):
        past = [dN[k, n - j] if n >= j else 0.0 for j in (1, 2, 3)]
        eta = pulse[n] @ states[k] + np.dot([-2.0, -1.0, -0.4], past)
        dN[k, n] = rng.random() < (np.exp(eta) if fitType == "poisson" else 1.0 / (1.0 + np.exp(-eta)))
    return dN, x0, DecodingAlgorithms._ssglm_build_history(dN, WINDOWS, BIN)


def _draw_limits(W, m, z):
    sd = np.sqrt(np.einsum("rrkk->rk", W))
    return m - z * sd, m + z * sd, sd


@pytest.mark.parametrize("fitType", ["poisson", "binomial"])
def test_stimulus_bands_have_the_width_of_the_posterior(fitType):
    xK, _, Wku, *_ = _em(_spikes(0.3, 1))
    np.random.seed(0)
    bands, _ = DecodingAlgorithms.ComputeStimulusCIs(fitType, xK, Wku, DELTA)
    if fitType == "poisson":
        states = np.log(bands * DELTA)
    else:
        states = np.log(bands * DELTA / (1.0 - bands * DELTA))
    low, high, sd = _draw_limits(Wku, xK, 1.96)
    assert np.max(np.abs(states[..., 0] - low) / sd) < 0.3
    assert np.max(np.abs(states[..., 1] - high) / sd) < 0.3


def test_rate_bands_have_the_width_of_the_posterior():
    dN = _spikes(0.3, 1)
    xK, _, Wku, *_ = _em(dN)
    before = Wku.copy()
    first, second = (0.02, 0.22), (0.34, 0.54)  # inside the first and the second pulse
    np.random.seed(0)
    rate, *_ = DecodingAlgorithms.computeSpikeRateCIs(xK, Wku, dN, *first, "poisson", DELTA, Mc=1500)
    difference, *_ = DecodingAlgorithms.computeSpikeRateDiffCIs(xK, Wku, dN, first, second, "poisson", DELTA, Mc=1500)
    assert np.array_equal(Wku, before)

    low, high, sd = _draw_limits(Wku, xK, 1.645)
    bands = np.log(np.asarray(rate.ci[0].data) * DELTA)
    assert np.max(np.abs(bands[:, 0] - low[0]) / sd[0]) < 0.3
    assert np.max(np.abs(bands[:, 1] - high[0]) / sd[0]) < 0.3

    z = np.random.default_rng(0).standard_normal((20000, 2, K))
    rates = np.exp(xK[:2] + z * sd[:2]) / DELTA
    expected = np.percentile(rates[:, 0] - rates[:, 1], [5, 95], axis=0).T
    width = expected[:, 1] - expected[:, 0]
    assert np.max(np.abs(np.asarray(difference.ci[0].data) - expected) / width[:, None]) < 0.12


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_standard_error_of_the_state_variance(seed):
    dN = _spikes(0.3, seed)
    xK, WK, Wku, Q, gamma, *_, x0 = _em(dN)
    sumXkTerms = DecodingAlgorithms.PPSS_EStep(np.eye(R), Q, x0, dN, NO_HISTORY, "poisson", DELTA, gamma, R)[4]
    before = Wku.copy()
    info = DecodingAlgorithms.estimateInfoMat(
        "poisson", dN, NO_HISTORY, np.eye(R), x0, xK, WK, Wku, Q, gamma, None, sumXkTerms, DELTA
    )
    assert np.array_equal(Wku, before)
    exact = np.zeros(R)
    for r in range(R):
        h = 0.1 * Q[r] * (np.arange(R) == r)
        left, middle, right = (_exact_logll(dN, np.sqrt(q), x0) for q in (Q - h, Q, Q + h))
        exact[r] = (2.0 * middle - left - right) / h[r] ** 2
    # A pulse whose likelihood is highest at zero variance has no standard error.
    variance, inside = np.diag(np.linalg.inv(info)), exact > 0
    assert np.array_equal(variance > 0, inside)
    assert inside.sum() >= 3
    assert np.allclose(np.sqrt(variance[inside]), 1.0 / np.sqrt(exact[inside]), rtol=0.3)


def test_fit_result_has_no_standard_error_without_positive_information():
    dN = _spikes(0.1, 0)[:5]
    xK, WK = np.tile(START[:, None], (1, 5)), np.tile(0.01 * np.eye(R)[:, :, None], (1, 1, 5))
    fit = DecodingAlgorithms.prepareEMResults(
        "poisson", 1, dN, NO_HISTORY[:5], xK, WK, np.full(R, 0.01), np.zeros(0), None, DELTA,
        np.diag([100.0, -5.0, 25.0, 4.0]),
    )
    assert np.allclose(np.asarray(fit.stats[0]["se"])[-R:], [0.1, np.nan, 0.2, 0.5], equal_nan=True)


def test_covariance_of_the_squared_steps_matches_draws():
    A = np.array([[0.9, 0.6], [-0.5, 0.8]])
    rng = np.random.default_rng(3)
    root = rng.standard_normal((8, 8)) / 3.0
    joint, mean, x0 = root @ root.T, rng.standard_normal((4, 2)), np.array([0.3, -0.2])
    x = mean + (rng.standard_normal((200000, 8)) @ root.T).reshape(-1, 4, 2)
    before = np.concatenate([np.broadcast_to(x0, (len(x), 1, 2)), x[:, :-1]], axis=1)
    sums = np.sum((x - before @ A.T) ** 2, axis=1)
    Wku = joint.reshape(4, 2, 4, 2).transpose(1, 3, 0, 2)
    expected = np.cov(sums.T)
    assert np.allclose(_ssglm_squared_step_cov(A, x0, mean.T, Wku), expected, atol=0.02 * expected.max())


def test_cross_covariance_is_symmetric_for_coupled_states():
    dN = _spikes(0.1, 0)
    A = np.eye(R) + np.diag(np.full(R - 1, 0.1), 1)
    Wku = DecodingAlgorithms.PPSS_EStep(A, np.full(R, 0.02), START, dN, NO_HISTORY, "poisson", DELTA, np.zeros(0), R)[2]
    joint = Wku.transpose(2, 0, 3, 1).reshape(R * K, R * K)
    assert np.allclose(joint, joint.T)
    assert np.linalg.eigvalsh(joint).min() > 0


@pytest.mark.parametrize("start", [0.0, -1.0, -3.0])
@pytest.mark.parametrize("fitType", ["poisson", "binomial"])
def test_history_coefficients_reach_their_maximum(fitType, start):
    dN, x0, HkAll = _trials_with_history(fitType)
    r = x0.size

    def logll(g):
        out = DecodingAlgorithms.PPSS_EStep(np.eye(r), Q, x0, dN, HkAll, fitType, BIN, g, r)
        return _ssglm_observed_logll(out[3], out[1], out[2])

    xK, WK, Wku, Q, gamma, *_, x0 = DecodingAlgorithms._ssglm_em(
        np.eye(r), np.full(r, 0.03), x0, dN, fitType, BIN, np.full(3, start), WINDOWS, r, HkAll
    )
    sumXkTerms = DecodingAlgorithms.PPSS_EStep(np.eye(r), Q, x0, dN, HkAll, fitType, BIN, gamma, r)[4]
    np.random.seed(0)
    info = np.diag(
        DecodingAlgorithms.estimateInfoMat(
            fitType, dN, HkAll, np.eye(r), x0, xK, WK, Wku, Q, gamma, WINDOWS, sumXkTerms, BIN, 100
        )
    )[r:]
    for j in range(3):
        h = 0.1 * (np.arange(3) == j)
        left, middle, right = (logll(g) for g in (gamma - h, gamma, gamma + h))
        assert np.isclose(info[j], (2.0 * middle - left - right) / 0.01, rtol=0.15)
        # The E-step is approximate, so the slope is not exactly zero.
        assert abs(right - left) / 0.2 / np.sqrt(info[j]) < 0.5


@pytest.mark.parametrize("fitType", ["poisson", "binomial"])
def test_history_window_without_spikes(fitType, monkeypatch):
    """A refractory period of one bin: the coefficient of the first window has no finite optimum."""
    dN, x0, _ = _trials_with_history(fitType)
    dN[:, 1:] *= dN[:, :-1] == 0  # no spike right after a spike
    HkAll, r = DecodingAlgorithms._ssglm_build_history(dN, WINDOWS, BIN), x0.size
    assert sum(float(Hk[:, 0] @ row) for Hk, row in zip(HkAll, dN, strict=True)) == 0
    calls, terms = [], decoding_algorithms._ssglm_history_terms
    monkeypatch.setattr(decoding_algorithms, "_ssglm_history_terms", lambda *a: calls.append(1) or terms(*a))

    xK, WK = np.tile(x0[:, None], (1, len(dN))), np.zeros((r, r, len(dN)))
    _, gamma = DecodingAlgorithms.PPSS_MStep(
        dN, HkAll, fitType, xK, WK, np.full(3, -1.0), BIN, np.eye(r), WINDOWS
    )
    assert gamma[0] == -10.0  # as MATLAB: a rate of practically zero
    assert np.all(np.abs(gamma[1:]) < 5.0)
    assert len(calls) <= 15 * len(dN)  # 300 Newton steps before


@pytest.mark.parametrize("withHistory", [False, True])
@pytest.mark.parametrize("fitType", ["poisson", "binomial"])
def test_fit_result_is_comparable_with_a_psth_model(fitType, withHistory):
    dN, _, _ = _trials_with_history(fitType)
    trains = []
    for row in dN[:12]:
        train = nspikeTrain(np.flatnonzero(row) * BIN, name="1", makePlots=-1)
        train.setMinTime(0.0)
        train.setMaxTime((row.size - 1) * BIN)
        trains.append(train)
    collection = SpikeTrainCollection(trains)
    windows = WINDOWS if withHistory else None
    r = 3
    _, _, Q, gamma, logll, fit = collection.ssglm(windows, r, 2, fitType, np.random.default_rng(0))

    # The standard errors belong to the estimates; they were all 1 before.
    se = np.asarray(fit.stats[0]["se"])[-(r + gamma.size):]
    known = np.isfinite(se)
    assert known[r:].all() and known[:r].any()  # some variances end near zero
    assert np.all(se[:r][known[:r]] < 0.5)
    assert np.all(Q[~known[:r]] < 0.01)
    assert not np.any(np.isclose(se, 1.0, atol=1e-6))

    # dev, AIC and BIC as Analysis.GLMFit computes them from the same rates.
    p = np.asarray(fit.lambda_signal.data).reshape(-1) * BIN
    y = np.concatenate([row for row in dN[:12]])
    likelihood = np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    dev = -2.0 * likelihood if fitType == "binomial" else 2.0 * np.sum(p - y - y * np.log(p))
    count = r * 12 + r + gamma.size
    assert np.isclose(np.ravel(fit.logLL)[0], likelihood)
    assert np.isclose(np.ravel(fit.AIC)[0], 2 * count + dev)
    assert np.isclose(np.ravel(fit.BIC)[0], np.log(y.size) * count + dev)
    assert np.isfinite(logll)
