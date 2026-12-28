"""Tests for Poisson observations in ``nstat.extras.latents.clds``."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import approx_fprime, minimize
from scipy.special import gammaln

from nstat.extras.latents._poisson_emissions import (
    expected_log_rates,
    poisson_e_step,
    update_poisson_weights,
)
from nstat.extras.latents._tv_smoother import smooth_time_varying
from nstat.extras.latents.clds import CLDSConfig, ConstantBasis, PeriodicBasis, fit_clds

TWO_PI = 2.0 * np.pi
GRID = np.linspace(0.0, TWO_PI, 60, endpoint=False)


def _simulate(rng, C, d, thetas):
    """Counts driven by a line attractor along the tangent at ``theta``."""
    ys = []
    for theta in thetas:
        radial = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
        x = np.empty((len(theta), 2))
        x[0] = rng.standard_normal(2)
        for t in range(len(theta) - 1):
            along = 0.9 * tangent[t] * (tangent[t] @ x[t])
            x[t + 1] = along + radial[t] + 0.2 * rng.standard_normal(2)
        ys.append(rng.poisson(np.exp(x @ C.T + d)).astype(float))
    return ys


def _random_walks(rng, lengths):
    return [rng.uniform(0, TWO_PI) + np.cumsum(0.5 * rng.standard_normal(n)) for n in lengths]


def _dataset(seed, n_trials, n_test=0, *, n_channels=30, rate=0.3, n_steps=80):
    rng = np.random.default_rng(seed)
    C = 0.5 * rng.standard_normal((n_channels, 2))
    d = np.log(rate) + 0.3 * rng.standard_normal(n_channels)
    us = _random_walks(rng, [n_steps] * (n_trials + n_test))
    ys = _simulate(rng, C, d, us)
    return ys[:n_trials], us[:n_trials], ys[n_trials:], us[n_trials:]


def _poisson(basis, **options):
    return CLDSConfig(2, basis, observation_model="poisson", **options)


def test_e_step_matches_a_general_purpose_optimizer():
    rng = np.random.default_rng(0)
    n_steps, dim, n_channels = 4, 2, 5
    size = n_steps * dim
    A = 0.4 * rng.standard_normal((1, n_steps, dim, dim))
    b = 0.3 * rng.standard_normal((1, n_steps, dim))
    Q, Q1 = 0.5 * np.eye(dim), np.array([[1.0, 0.3], [0.3, 0.8]])
    m = rng.standard_normal((1, dim))
    C = 0.6 * rng.standard_normal((1, n_steps, n_channels, dim))
    d = 0.2 * rng.standard_normal((1, n_steps, n_channels))
    y = rng.poisson(1.5, (1, n_steps, n_channels)).astype(float)

    # Joint Gaussian prior of the stacked states.
    lower = np.eye(size)
    noise = np.zeros((size, size))
    drift = np.zeros(size)
    noise[:dim, :dim], drift[:dim] = Q1, m[0]
    for t in range(n_steps - 1):
        now, following = slice(t * dim, (t + 1) * dim), slice((t + 1) * dim, (t + 2) * dim)
        lower[following, now] = -A[0, t]
        noise[following, following], drift[following] = Q, b[0, t]
    prior_mean = np.linalg.solve(lower, drift)
    prior_precision = lower.T @ np.linalg.solve(noise, lower)
    stacked = np.zeros((n_steps * n_channels, size))
    for t in range(n_steps):
        stacked[t * n_channels : (t + 1) * n_channels, t * dim : (t + 1) * dim] = C[0, t]
    offset, counts = d.reshape(-1), y.reshape(-1)
    tril = np.tril_indices(size)
    diagonal = tril[0] == tril[1]

    def unpack(theta):
        L = np.zeros((size, size))
        L[tril] = np.where(diagonal, np.exp(theta[size:]), theta[size:])
        return theta[:size], L

    def negative_bound(theta):
        mean, L = unpack(theta)
        projected = stacked @ L
        linear = stacked @ mean + offset
        rate = np.exp(linear + 0.5 * np.sum(projected**2, axis=1))
        shift = mean - prior_mean
        divergence = 0.5 * (
            np.sum((prior_precision @ L) * L)
            + shift @ prior_precision @ shift
            - size
            - np.linalg.slogdet(prior_precision)[1]
        ) - np.sum(np.log(np.diag(L)))
        value = divergence - np.sum(counts * linear - rate - gammaln(counts + 1))
        grad_mean = prior_precision @ shift - stacked.T @ (counts - rate)
        grad_L = prior_precision @ L + stacked.T @ (rate[:, None] * projected)
        grad_L[np.diag_indices(size)] -= 1.0 / np.diag(L)
        packed = grad_L[tril] * np.where(diagonal, np.exp(theta[size:]), 1.0)
        return value, np.concatenate([grad_mean, packed])

    best = minimize(
        negative_bound, np.zeros(size + len(tril[0])), jac=True, method="BFGS",
        options={"gtol": 1e-9, "maxiter": 5000},
    )
    mean, L = unpack(best.x)

    def smoother(J, h):
        return smooth_time_varying(A, b, Q, m, Q1, J, h)

    valid = np.ones((1, n_steps), dtype=bool)
    smoothed, bound = poisson_e_step(smoother, C, d, y, valid)
    np.testing.assert_allclose(bound[0], -best.fun, rtol=1e-8)
    np.testing.assert_allclose(smoothed.means.reshape(-1), mean, atol=1e-4)
    covariance = L @ L.T
    for t in range(n_steps):
        block = slice(t * dim, (t + 1) * dim)
        np.testing.assert_allclose(
            smoothed.covariances[0, t], covariance[block, block], atol=1e-4
        )


@pytest.mark.parametrize("count", [0.0, 1.0, 6.0])
def test_bound_is_just_below_the_exact_marginal_likelihood(count):
    loading, offset = 0.8, 0.2
    x = np.linspace(-12.0, 12.0, 20001)
    log_joint = (
        count * (loading * x + offset) - np.exp(loading * x + offset)
        - gammaln(count + 1) - 0.5 * x**2 - 0.5 * np.log(TWO_PI)
    )
    exact = np.log(np.sum(np.exp(log_joint)) * (x[1] - x[0]))

    def smoother(J, h):
        A = np.zeros((1, 1, 1, 1))
        return smooth_time_varying(
            A, A[..., 0], np.eye(1), np.zeros((1, 1)), np.eye(1), J, h
        )

    _, bound = poisson_e_step(
        smoother, np.full((1, 1, 1, 1), loading), np.full((1, 1, 1), offset),
        np.full((1, 1, 1), count), np.ones((1, 1), dtype=bool),
    )
    assert exact - 0.02 < bound[0] <= exact + 1e-9


@pytest.mark.parametrize("offset", [False, True])
def test_weight_update_reaches_the_maximum(offset):
    rng = np.random.default_rng(1)
    n, dim = 60, 2
    phi = PeriodicBasis(lengthscale=1.5)(rng.uniform(0, TWO_PI, n))
    means = rng.standard_normal((n, dim))
    factors = 0.3 * rng.standard_normal((n, dim, dim))
    covariances = factors @ np.swapaxes(factors, 1, 2)
    y = rng.poisson(1.0, (n, 3)).astype(float)
    baseline = np.array([-0.5, 0.0, 0.5])
    shape = (phi.shape[1], dim + int(offset), 3)

    def objective(flat):
        weights = flat.reshape(shape)
        values = np.einsum("ta,ain->tni", phi, weights)
        d = baseline + (values[..., dim] if offset else 0.0)
        linear, log_rate = expected_log_rates(values[..., :dim], d, means, covariances)
        return np.sum(y * linear - np.exp(log_rate)) - 0.5 * np.sum(flat**2)

    weights = update_poisson_weights(
        np.zeros(shape), baseline, phi, means, covariances, y, offset=offset
    )
    slope_before = approx_fprime(np.zeros(weights.size), objective, 1e-6)
    slope = approx_fprime(weights.ravel(), objective, 1e-6)
    assert np.abs(slope_before).max() > 1.0
    assert np.abs(slope).max() < 1e-3


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"emission_basis": PeriodicBasis(lengthscale=2.0)},
        {"emission_offset": False},
        {"init": "prior", "initial_basis": PeriodicBasis()},
    ],
)
def test_em_never_lowers_the_bound(options):
    rng = np.random.default_rng(3)
    us = _random_walks(rng, [40, 1, 65, 30, 52])
    C = 0.6 * rng.standard_normal((12, 2))
    ys = _simulate(rng, C, np.full(12, -0.5), us)
    fit = fit_clds(ys, us, config=_poisson(PeriodicBasis(), max_iter=25, tol=1e-12, **options))
    trace = fit.log_posterior_trace
    assert len(trace) > 5
    assert np.diff(trace).min() > -1e-7 * abs(trace[-1])


def test_extreme_counts_and_silent_channels_stay_finite():
    ys, us, _, _ = _dataset(4, 6, n_channels=10)
    ys[0][10] = 400.0
    for y in ys:
        y[:, 3] = 0.0
    fit = fit_clds(ys, us, config=_poisson(PeriodicBasis(), max_iter=15))
    trace = fit.log_posterior_trace
    assert np.all(np.isfinite(trace))
    assert np.diff(trace).min() > -1e-7 * abs(trace[-1])
    assert np.all(np.isfinite(fit.emissions(GRID)[1]))


@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_ring_attractor_from_sparse_counts(seed):
    ys, us, ys_test, us_test = _dataset(seed, 30, 10)
    varying = fit_clds(ys, us, config=_poisson(PeriodicBasis(), max_iter=60))
    constant = fit_clds(ys, us, config=_poisson(ConstantBasis(), max_iter=60))
    sizes = np.abs(varying.eigenvalues(GRID))
    assert np.abs(sizes[:, 0] - 0.9).mean() < 0.08
    assert sizes[:, 1].mean() < 0.2
    n_bins = sum(len(y) for y in ys_test)
    gain = varying.log_likelihood(ys_test, us_test) - constant.log_likelihood(ys_test, us_test)
    assert gain / n_bins > 0.1


def test_co_smoothing_predicts_held_out_counts_without_seeing_them():
    ys, us, ys_test, us_test = _dataset(5, 20, 5)
    fit = fit_clds(ys, us, config=_poisson(PeriodicBasis(), max_iter=30))
    held_out = [2, -1]
    predicted = fit.co_smooth(ys_test, us_test, held_out)
    altered = [y.copy() for y in ys_test]
    for y in altered:
        y[:, held_out] = 7.0
    for first, second in zip(predicted, fit.co_smooth(altered, us_test, held_out)):
        np.testing.assert_allclose(first, second)

    channels = np.arange(30)[:15]
    rates = np.vstack(fit.co_smooth(ys_test, us_test, channels))
    counts = np.vstack(ys_test)[:, channels]
    mean = np.vstack(ys)[:, channels].mean(axis=0)

    def score(rate):
        return np.sum(counts * np.log(rate) - rate)

    bits_per_spike = (score(rates) - score(np.broadcast_to(mean, rates.shape))) / (
        counts.sum() * np.log(2)
    )
    assert bits_per_spike > 0.1


def test_canonicalization_preserves_the_bound():
    ys, us, _, _ = _dataset(6, 8)
    fits = [
        fit_clds(ys, us, config=_poisson(PeriodicBasis(), max_iter=8, canonicalize=flag))
        for flag in (True, False)
    ]
    first, second = (fit.log_likelihood(ys, us) for fit in fits)
    np.testing.assert_allclose(first, second, rtol=1e-7)


def test_poisson_defaults_and_validation():
    ys, us, _, _ = _dataset(7, 3, n_channels=6)
    assert _poisson(PeriodicBasis()).emission_offset is True
    assert CLDSConfig(2, PeriodicBasis()).emission_offset is False
    with pytest.raises(ValueError, match="observation_model"):
        CLDSConfig(2, PeriodicBasis(), observation_model="binomial")
    config = _poisson(PeriodicBasis(), max_iter=2)
    with pytest.raises(ValueError, match="counts"):
        fit_clds([np.sqrt(y) for y in ys], us, config=config)
    with pytest.raises(ValueError, match="counts"):
        fit_clds([y - 1.0 for y in ys], us, config=config)
    fit = fit_clds(ys, us, config=config)
    assert fit.observation_covariance is None
    with pytest.raises(ValueError, match="counts"):
        fit.smooth([y + 0.5 for y in ys], us)
