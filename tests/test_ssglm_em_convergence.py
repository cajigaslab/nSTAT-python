"""PPSS_EM must run until it has converged, judged against exact integration.

With unit-pulse basis functions and no spike history, every pulse of the
state-space GLM (Czanner et al. 2008) is a scalar random walk over trials with
Poisson counts.  Its likelihood can be computed to any accuracy on a grid.

Until v0.7.0 the loop ended when the expected complete-data log-likelihood
fell.  That value leaves out the second term of Eq. A6, and it falls at once
when the state variance has to grow from its start value, so EM returned the
start value after two or three steps.  EM also kept the state before trial 1 at
its start value, which the paper estimates (theta_0).
"""

from __future__ import annotations

import numpy as np
import pytest

from nstat import DecodingAlgorithms
from nstat.decoding_algorithms import _ssglm_observed_logll, _ssglm_posterior_logdet

K, R, WIDTH, DELTA = 40, 4, 15, 0.02  # trials, pulses, bins per pulse, bin width (s)
PULSE = np.repeat(np.eye(R), WIDTH, axis=0)
START = np.log(0.16) + np.array([0.0, 0.4, -0.5, 0.2])
NO_HISTORY = [np.zeros((R * WIDTH, 0))] * K


def _spikes(walk_sd: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = START + np.cumsum(walk_sd * rng.standard_normal((K, R)), axis=0)
    return rng.poisson(np.exp(theta @ PULSE.T)).astype(float)


def _exact_logll(dN: np.ndarray, sd: np.ndarray, x0: np.ndarray = START, points: int = 1001) -> float:
    """Log-likelihood by quadrature, without the factorials of the counts."""
    return float(_exact_logll_of_pulses(dN, sd, x0, points).sum())


def _exact_logll_of_pulses(dN, sd, x0, points):
    counts, totals = dN @ PULSE, []
    for s, start, walk in zip(counts.T, x0, np.maximum(sd, 0.02)):
        span = max(8.0 * walk * np.sqrt(K), 4.0)
        x = np.linspace(start - span, start + span, points)
        dx = x[1] - x[0]

        def normal(e, walk=walk):
            return np.exp(-0.5 * (e / walk) ** 2) / (walk * np.sqrt(2.0 * np.pi))

        step = normal(x[:, None] - x[None]) * dx
        peak = s * np.log(np.maximum(s, 1.0) / WIDTH) - s  # keeps the numbers in range
        p, total = normal(x - start), 0.0
        for k in range(K):
            p = (p if k == 0 else step @ p) * np.exp(s[k] * x - WIDTH * np.exp(x) - peak[k])
            mass = p.sum() * dx
            total += np.log(mass) + peak[k]
            p /= mass
        totals.append(total)
    return np.array(totals)


def _em(dN, q0=0.01, x0=START):
    """The outputs of ``PPSS_EM``, then the state before trial 1."""
    return DecodingAlgorithms._ssglm_em(
        np.eye(R), np.full(R, q0), x0, dN, "poisson", DELTA, np.zeros(0), None, R, NO_HISTORY
    )


def _estep(dN, q, x0=START):
    return DecodingAlgorithms.PPSS_EStep(
        np.eye(R), q, x0, dN, NO_HISTORY, "poisson", DELTA, np.zeros(0), R
    )


def test_posterior_logdet_matches_the_joint_covariance():
    _, W, Wku, *_ = _estep(_spikes(0.1, 0), np.full(R, 0.01))
    joint = np.block([[Wku[:, :, i, j] for j in range(K)] for i in range(K)])
    sign, logdet = np.linalg.slogdet(joint)
    assert sign > 0
    assert np.isclose(_ssglm_posterior_logdet(W, Wku), logdet, rtol=1e-8)


@pytest.mark.parametrize("walk_sd", [0.03, 0.1, 0.15])
def test_observed_logll_is_close_to_the_exact_value(walk_sd):
    dN = _spikes(walk_sd, 1)
    _, W, Wku, expected, *_ = _estep(dN, np.full(R, walk_sd**2))
    exact = _exact_logll(dN, np.full(R, walk_sd))
    assert abs(_ssglm_observed_logll(expected, W, Wku) - exact) < 1.0


@pytest.mark.parametrize("seed", range(4))
def test_em_leaves_a_start_value_that_is_too_small(seed):
    """The state SD is 0.3 per trial and EM starts at 0.1.

    A pulse can still end near zero: with a free start state, the likelihood of
    the first pulse of seed 2 is highest there.
    """
    dN = _spikes(0.3, seed)
    xK, WK, Wku, Qhat, _, logll, QhatAll, _, nIter, _, x0 = _em(dN)
    assert nIter > 10
    assert 0.18 < np.sqrt(np.max(Qhat)) < 0.5
    gain = _exact_logll(dN, np.sqrt(Qhat), x0) - _exact_logll(dN, np.full(R, 0.1))
    assert gain > 5.0, gain

    # States, variance, start state and likelihood belong to the same step.
    assert QhatAll.shape == (R, nIter + 1)
    x, W, cross, expected, *_ = _estep(dN, Qhat, x0)
    assert np.allclose(x, xK) and np.allclose(W, WK) and np.allclose(cross, Wku)
    assert np.isclose(_ssglm_observed_logll(expected, W, cross), logll)


@pytest.mark.parametrize("seed", range(3))
def test_em_estimates_the_state_before_trial_1(seed):
    """The start value is 1.2 too high, like the mean over all trials of a neuron that learns."""
    dN = _spikes(0.2, seed)
    *_, Qhat, _, _, _, _, _, _, x0 = _em(dN, x0=START + 1.2)
    sd = np.sqrt(Qhat)
    for r in range(R):
        h = 0.3 * (np.arange(R) == r)
        left, middle, right = (_exact_logll(dN, sd, x) for x in (x0 - h, x0, x0 + h))
        curvature = (2.0 * middle - left - right) / 0.3**2
        assert curvature > 0
        # Distance to the maximum of the exact likelihood, in standard errors.
        assert abs(right - left) / 0.6 / np.sqrt(curvature) < 0.3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_em_reaches_the_exact_maximum(seed):
    """No other variance and start state on a grid explain the spikes of a pulse much better.

    In 56 simulated pulses with this state SD of 0.2, EM ended at most 0.6 below the
    best point of the grid.  With an SD of 0.3, 4 of 56 pulses ended 1 to 3 below: the
    filter of the paper evaluates the rate at the prediction, theta_k|k-1 (Appendix A).
    """
    dN = _spikes(0.2, seed)
    *_, Qhat, _, _, _, _, _, _, x0 = _em(dN)
    reached = _exact_logll_of_pulses(dN, np.sqrt(Qhat), x0, 401)
    grid = [
        _exact_logll_of_pulses(dN, np.full(R, sd), START + shift, 401)
        for sd in (0.03, 0.1, 0.15, 0.2, 0.3, 0.4)
        for shift in (-1.5, -1.0, -0.5, -0.2, 0.1, 0.4, 0.8)
    ]
    assert np.all(reached > np.max(grid, axis=0) - 1.0)


def test_estep_logll_is_finite_for_many_basis_functions():
    """prod(Q) underflows to zero for 80 variances of 1e-5; the sum of logs does not."""
    r = 80
    dN = np.random.default_rng(0).poisson(0.05, (5, r)).astype(float)
    out = DecodingAlgorithms.PPSS_EStep(
        np.eye(r), np.full(r, 1e-5), np.full(r, -3.0), dN, [np.zeros((r, 0))] * 5, "poisson", 0.001, np.zeros(0), r
    )
    assert np.isfinite(out[3])


def test_forward_backward_returns_the_states_of_its_best_pass(monkeypatch):
    original, passes = DecodingAlgorithms._ssglm_em, []

    def scripted(*args):
        out = list(original(*args))
        if passes:  # every later pass is worse and has other states
            out[0], out[5] = out[0] + 1.0, passes[0][5] - 100.0
        out[9] = True  # no backward pass
        passes.append(out)
        return tuple(out)

    monkeypatch.setattr(DecodingAlgorithms, "_ssglm_em", staticmethod(scripted))
    dN = _spikes(0.1, 0)[:10]
    out = DecodingAlgorithms.PPSS_EMFB(
        np.eye(R), np.full(R, 0.01), START, dN, "poisson", DELTA, np.zeros(0), None, R
    )
    assert len(passes) == 2
    assert np.allclose(out[0], passes[0][0])
    assert np.allclose(out[3], passes[0][3])
    assert np.isclose(out[8], passes[0][5])
