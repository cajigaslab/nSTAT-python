"""Tests for ``nstat.extras.latents.clds`` (NumPy/SciPy only)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_sylvester

from nstat import DecodingAlgorithms, nspikeTrain
from nstat.extras.latents import clds as clds_module
from nstat.extras.latents._tv_smoother import smooth_time_varying
from nstat.extras.latents.clds import (
    CLDSConfig,
    ConstantBasis,
    IntervalBasis,
    PeriodicBasis,
    ProductBasis,
    clds_arrays_from_trials,
    fit_clds,
)
from nstat.trial import Covariate, CovariateCollection, SpikeTrainCollection, Trial

TWO_PI = 2.0 * np.pi
GRID = np.linspace(0.0, TWO_PI, 60, endpoint=False)


# ----------------------------------------------------------------------
# Simulation helpers
# ----------------------------------------------------------------------


def _ring_dynamics(theta, leak=0.1):
    """Line attractor along the tangent at ``theta`` (paper Eqs. 11-12)."""
    radial = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    return (1.0 - leak) * tangent[..., :, None] * tangent[..., None, :], radial


def _simulate(rng, C, thetas, dynamics=_ring_dynamics, noise=0.5):
    ys = []
    for theta in thetas:
        A, b = dynamics(theta)
        x = np.empty((len(theta), 2))
        x[0] = rng.standard_normal(2)
        for t in range(len(theta) - 1):
            x[t + 1] = A[t] @ x[t] + b[t] + 0.2 * rng.standard_normal(2)
        ys.append(x @ C.T + noise * rng.standard_normal((len(theta), len(C))))
    return ys


def _random_walks(rng, n_trials, n_steps=100):
    steps = 0.5 * rng.standard_normal((n_trials, n_steps))
    return list(np.cumsum(steps, axis=1) + rng.uniform(0, TWO_PI, (n_trials, 1)))


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ----------------------------------------------------------------------
# Bases
# ----------------------------------------------------------------------


@pytest.mark.parametrize("lengthscale", [0.3, 0.5, 1.0, 3.0])
def test_periodic_basis_reproduces_its_kernel(lengthscale):
    basis = PeriodicBasis(lengthscale=lengthscale, scale=1.7, period=5.0)
    u = np.linspace(0.0, 5.0, 40)
    phi = basis(u)
    phase = TWO_PI * (u[:, None] - u) / 5.0
    kernel = 1.7**2 * np.exp(-2.0 * np.sin(0.5 * phase) ** 2 / lengthscale**2)
    assert phi.shape == (40, basis.size)
    assert np.abs(phi @ phi.T - kernel).max() <= 0.01 * 1.7**2 + 1e-12
    np.testing.assert_allclose(basis(u), basis(u + 5.0), atol=1e-12)


@pytest.mark.parametrize("lengthscale", [0.1, 0.3, 0.5, 1.0, 5.0])
def test_interval_basis_reproduces_its_kernel(lengthscale):
    basis = IntervalBasis(-1.0, 2.0, lengthscale=lengthscale, scale=0.8)
    u = np.linspace(-1.0, 2.0, 40)
    phi = basis(u)
    kernel = 0.8**2 * np.exp(-0.5 * (u[:, None] - u) ** 2 / lengthscale**2)
    assert np.abs(phi @ phi.T - kernel).max() < 0.03 * 0.8**2


def test_product_basis_multiplies_kernels():
    first, second = PeriodicBasis(), IntervalBasis(0.0, 1.0, lengthscale=0.5)
    product = ProductBasis((first, second))
    u = np.column_stack([np.linspace(0, 6, 25), np.linspace(0, 1, 25)])
    phi, phi_1, phi_2 = product(u), first(u[:, 0]), second(u[:, 1])
    assert phi.shape == (25, first.size * second.size) == (25, product.size)
    np.testing.assert_allclose(
        phi @ phi.T, (phi_1 @ phi_1.T) * (phi_2 @ phi_2.T), atol=1e-12
    )


def test_basis_validation():
    with pytest.raises(ValueError, match="odd"):
        PeriodicBasis(n_basis=4)
    with pytest.raises(ValueError, match="lengthscale"):
        PeriodicBasis(lengthscale=0.0)
    with pytest.raises(ValueError, match="upper"):
        IntervalBasis(1.0, 1.0, lengthscale=1.0)
    with pytest.raises(ValueError, match="must lie in"):
        IntervalBasis(0.0, 1.0, lengthscale=1.0)(np.array([1.5]))
    with pytest.raises(ValueError, match="two components"):
        ProductBasis((PeriodicBasis(),))


# ----------------------------------------------------------------------
# E-step and M-step against independent references
# ----------------------------------------------------------------------


@pytest.mark.parametrize("offset", [False, True])
def test_e_step_matches_dense_joint_gaussian(offset):
    """Unequal trials, varying matrices, correlated noise vs. brute force."""
    rng = np.random.default_rng(3)
    dim, n_outputs, lengths = 2, 4, (6, 3)
    us = [rng.uniform(0, TWO_PI, n) for n in lengths]
    ys = [rng.standard_normal((n, n_outputs)) for n in lengths]
    basis = PeriodicBasis(n_basis=3)
    config = CLDSConfig(dim, basis, emission_basis=basis, emission_offset=offset)
    root = rng.standard_normal((n_outputs, n_outputs))
    params = clds_module._Params(
        dynamics=0.5 * rng.standard_normal((3, dim + 1, dim)),
        emissions=rng.standard_normal((3, dim + offset, n_outputs)),
        initial=rng.standard_normal((1, 1, dim)),
        Q=np.array([[0.4, 0.1], [0.1, 0.3]]),
        R=root @ root.T + 0.2 * np.eye(n_outputs),
        Q1=np.array([[1.0, 0.3], [0.3, 0.8]]),
    )
    data = clds_module._pad(ys, us)
    smoothed, log_likelihoods = clds_module._e_step(
        params, clds_module._featurize(config, data.u), data
    )

    for k, (y, u, n) in enumerate(zip(ys, us, lengths)):
        A, b = clds_module._dynamics_at(params.dynamics, basis(u))
        emissions = np.swapaxes(np.tensordot(basis(u), params.emissions, axes=1), 1, 2)
        d = emissions[..., dim] if offset else np.zeros((n, n_outputs))
        mean = np.zeros((n, dim))
        cov = np.zeros((n, dim, n, dim))
        mean[0], cov[0, :, 0, :] = params.initial[0, 0], params.Q1
        for t in range(1, n):
            mean[t] = A[t - 1] @ mean[t - 1] + b[t - 1]
            for s in range(t):
                cov[t, :, s, :] = A[t - 1] @ cov[t - 1, :, s, :]
                cov[s, :, t, :] = cov[t, :, s, :].T
            cov[t, :, t, :] = A[t - 1] @ cov[t - 1, :, t - 1, :] @ A[t - 1].T + params.Q
        P = cov.reshape(n * dim, n * dim)
        C = np.zeros((n, n_outputs, n, dim))
        C[np.arange(n), :, np.arange(n), :] = emissions[..., :dim]
        C = C.reshape(n * n_outputs, n * dim)
        V = C @ P @ C.T + np.kron(np.eye(n), params.R)
        residual = (y - d).ravel() - C @ mean.ravel()
        gain = np.linalg.solve(V, C @ P).T
        posterior_mean = (mean.ravel() + gain @ residual).reshape(n, dim)
        posterior_cov = (P - gain @ C @ P).reshape(n, dim, n, dim)
        log_likelihood = -0.5 * (
            n * n_outputs * np.log(TWO_PI)
            + np.linalg.slogdet(V)[1]
            + residual @ np.linalg.solve(V, residual)
        )
        np.testing.assert_allclose(smoothed.means[k, :n], posterior_mean, atol=1e-10)
        for t in range(n):
            np.testing.assert_allclose(
                smoothed.covariances[k, t], posterior_cov[t, :, t, :], atol=1e-10
            )
        for t in range(n - 1):
            np.testing.assert_allclose(
                smoothed.cross_covariances[k, t], posterior_cov[t + 1, :, t, :], atol=1e-10
            )
        assert log_likelihoods[k] == pytest.approx(log_likelihood, abs=1e-9)


def test_smoother_handles_nearly_noiseless_observations():
    J = np.broadcast_to(1e12 * np.eye(2), (1, 5, 2, 2))
    target = np.arange(10.0).reshape(1, 5, 2)
    out = smooth_time_varying(
        np.broadcast_to(np.eye(2), (1, 5, 2, 2)), np.zeros((1, 5, 2)), np.eye(2),
        np.zeros((1, 2)), np.eye(2), J, 1e12 * target,
    )
    np.testing.assert_allclose(out.means, target, atol=1e-8)
    assert np.linalg.eigvalsh(out.covariances).min() > 0


def test_weight_update_solves_the_corrected_normal_equations():
    """Pins ``+Phi'Phi`` for the bias block; the paper's Eq. 20 prints a minus."""
    rng = np.random.default_rng(0)
    n, dim = 400, 2
    basis = PeriodicBasis(n_basis=5)
    phi = basis(rng.uniform(0, TWO_PI, n))
    x = rng.standard_normal((n, dim))
    truth = rng.standard_normal((5, dim + 1, dim))
    noise = np.array([[0.3, 0.1], [0.1, 0.2]])
    z = np.hstack([x, np.ones((n, 1))])
    design = np.einsum("na,ni->nai", phi, z).reshape(n, -1)
    target = design @ truth.reshape(-1, dim) + rng.multivariate_normal([0, 0], noise, n)

    # The package's statistics for the dynamics, with x known exactly.
    data = clds_module._pad([np.zeros((2, 1))] * n, [np.zeros(2)] * n)
    means = np.stack([x, target], axis=1)
    zeros = np.zeros((n, 2, dim, dim))
    smoothed = clds_module.SmootherOutput(means, zeros, zeros[:, 1:], np.zeros(n))
    regression = clds_module._dynamics_regression(
        smoothed, means[..., None] * means[..., None, :], np.stack([phi, phi], axis=1), data
    )
    weights = regression.solve(noise).reshape(-1, dim)

    expected = solve_sylvester(design.T @ design, noise, design.T @ target)
    np.testing.assert_allclose(weights, expected, atol=1e-10)
    gradient = np.linalg.solve(noise, (design.T @ (target - design @ weights)).T).T - weights
    assert np.abs(gradient).max() < 1e-8
    residual = target - design @ weights
    np.testing.assert_allclose(
        regression.residual_covariance(weights), residual.T @ residual / n, atol=1e-10
    )


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"init": "prior"},
        {"emission_basis": PeriodicBasis(n_basis=3), "emission_offset": True},
        {"observation_noise": "full", "initial_basis": PeriodicBasis(n_basis=3)},
    ],
    ids=["default", "prior-init", "varying-emissions", "full-noise"],
)
def test_em_never_lowers_the_log_posterior(options):
    rng = np.random.default_rng(1)
    us = [u[: rng.integers(20, 60)] for u in _random_walks(rng, 6)]
    ys = _simulate(rng, rng.standard_normal((6, 2)), us)
    config = CLDSConfig(2, PeriodicBasis(), max_iter=60, tol=1e-12, **options)
    trace = fit_clds(ys, us, config=config).log_posterior_trace
    assert np.diff(trace).min() > -1e-8 * np.abs(trace).max()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_ring_attractor_and_beats_constant_model(seed):
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((10, 2))
    us, us_test = _random_walks(rng, 20), _random_walks(rng, 10)
    ys, ys_test = _simulate(rng, C, us), _simulate(rng, C, us_test)
    fit = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis()))
    constant = fit_clds(ys, us, config=CLDSConfig(2, ConstantBasis()))

    A_true, b_true = _ring_dynamics(GRID)
    A, b = fit.dynamics(GRID)
    to_true = np.linalg.pinv(C) @ fit.emissions(GRID[:1])[0][0]
    assert _rmse(to_true @ A @ np.linalg.inv(to_true), A_true) < 0.06
    assert _rmse(b @ to_true.T, b_true) < 0.06
    np.testing.assert_allclose(fit.eigenvalues(GRID).real.mean(axis=0), [0.9, 0.0], atol=0.05)
    # The true fixed points lie on the unit ring.  Errors in b are amplified by
    # up to 1 / (1 - 0.9), hence the looser bound.
    assert _rmse(fit.fixed_points(GRID) @ to_true.T, b_true) < 0.3

    per_bin = (
        fit.log_likelihood(ys_test, us_test) - constant.log_likelihood(ys_test, us_test)
    ) / sum(map(len, us_test))
    assert per_bin > 0.5


def test_no_advantage_when_dynamics_do_not_depend_on_the_covariate():
    rng = np.random.default_rng(5)
    A, b = np.array([[0.9, -0.2], [0.2, 0.9]]), np.array([0.1, 0.0])

    def fixed(theta):
        return np.broadcast_to(A, (len(theta), 2, 2)), np.broadcast_to(b, (len(theta), 2))

    C = rng.standard_normal((8, 2))
    us, us_test = _random_walks(rng, 10), _random_walks(rng, 20)
    ys, ys_test = _simulate(rng, C, us, fixed), _simulate(rng, C, us_test, fixed)
    varying = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis()))
    constant = fit_clds(ys, us, config=CLDSConfig(2, ConstantBasis()))
    per_bin = (
        varying.log_likelihood(ys_test, us_test) - constant.log_likelihood(ys_test, us_test)
    ) / sum(map(len, us_test))
    assert -0.05 < per_bin < 0.0


def test_interpolates_to_unseen_conditions():
    """One angle per trial; a 45-degree gap is withheld from training."""
    rng = np.random.default_rng(7)
    C = rng.standard_normal((10, 2))
    angles = np.linspace(np.pi / 4, TWO_PI, 24)  # nothing in (0, pi/4)
    us = [np.full(40, a) for a in angles]
    us_test = [np.full(40, a) for a in np.linspace(0.2, 0.6, 8)]
    ys, ys_test = _simulate(rng, C, us), _simulate(rng, C, us_test)
    varying = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis()))
    constant = fit_clds(ys, us, config=CLDSConfig(2, ConstantBasis()))
    assert varying.log_likelihood(ys_test, us_test) > constant.log_likelihood(ys_test, us_test)


def test_constant_basis_with_weak_prior_agrees_with_kf_em_steps():
    """Without covariate dependence the fit is a maximum-likelihood LDS.

    Continuing from it with nstat's native ``KF_EM`` steps must neither raise
    the marginal likelihood nor move the model far.  The steps are not exact
    EM updates (they mirror MATLAB boundary and ordering choices), so a small
    drift is expected.
    """
    rng = np.random.default_rng(11)
    n = 500
    A_true = np.array([[0.9, -0.3], [0.3, 0.9]])

    def fixed(theta):
        return np.broadcast_to(A_true, (len(theta), 2, 2)), np.zeros((len(theta), 2))

    us = [np.zeros(n)]
    ys = _simulate(rng, rng.standard_normal((5, 2)), us, fixed)
    weak = ConstantBasis(scale=1e3)
    fit = fit_clds(
        ys, us,
        config=CLDSConfig(
            2, weak, emission_basis=weak, initial_basis=weak, emission_offset=True, max_iter=100
        ),
    )
    at_zero = us[0][:1]
    A, (C, d) = fit.dynamics(at_zero)[0][0], (m[0] for m in fit.emissions(at_zero))
    # KF_EM has no dynamics bias: move the origin to the fixed point.
    offset = d + C @ fit.fixed_points(at_zero)[0]
    x0, P0 = np.zeros(2), np.eye(2)

    def marginal(A, Q, C, R, offset):
        residual = ys[0] - np.ravel(offset)
        weighted = residual @ np.linalg.inv(R)
        out = smooth_time_varying(
            np.broadcast_to(A, (1, n, 2, 2)), np.zeros((1, n, 2)), Q, x0[None], P0,
            np.broadcast_to(C.T @ np.linalg.inv(R) @ C, (1, n, 2, 2)), (weighted @ C)[None],
        )
        constant = n * np.linalg.slogdet(TWO_PI * R)[1] + np.sum(weighted * residual)
        return out.log_normalizer[0] - 0.5 * constant

    params = (A, fit.dynamics_covariance, C, fit.observation_covariance, offset)
    start = marginal(*params)
    for _ in range(10):
        *params, offset = params
        states, _, _, sums = DecodingAlgorithms.KF_EStep(*params, ys[0].T, offset, x0, P0)
        params = DecodingAlgorithms.KF_MStep(ys[0].T, states, x0, P0, sums)[:5]
    # The first-state prior differs from the fitted one, hence the small slack.
    assert -0.02 * n < marginal(*params) - start < 0.5
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(params[0])),
        np.sort_complex(fit.eigenvalues(at_zero)[0]),
        atol=0.03,
    )


def test_canonicalization_preserves_the_likelihood_and_orders_emissions():
    rng = np.random.default_rng(2)
    us = _random_walks(rng, 5)
    ys = _simulate(rng, rng.standard_normal((6, 2)), us)
    options = {"emission_basis": PeriodicBasis(n_basis=3), "max_iter": 15}
    raw = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis(), canonicalize=False, **options))
    fit = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis(), **options))
    assert fit.log_likelihood(ys, us) == pytest.approx(raw.log_likelihood(ys, us), rel=1e-9)
    np.testing.assert_allclose(
        np.sort_complex(fit.eigenvalues(GRID)), np.sort_complex(raw.eigenvalues(GRID)), atol=1e-7
    )
    C = fit.emissions(np.concatenate(us))[0]
    gram = np.mean(np.swapaxes(C, 1, 2) @ C, axis=0)
    assert abs(gram[0, 1]) < 1e-8 * gram[0, 0]
    assert gram[0, 0] >= gram[1, 1]


def test_fit_does_not_depend_on_units():
    rng = np.random.default_rng(4)
    us = _random_walks(rng, 5)
    ys = _simulate(rng, rng.standard_normal((6, 2)), us)
    config = CLDSConfig(2, PeriodicBasis(), max_iter=20)
    fit = fit_clds(ys, us, config=config)
    rescaled = fit_clds([1e3 * y for y in ys], us, config=config)
    np.testing.assert_allclose(rescaled.dynamics(GRID)[0], fit.dynamics(GRID)[0], atol=1e-6)
    np.testing.assert_allclose(
        rescaled.emissions(GRID)[0], 1e3 * fit.emissions(GRID)[0], rtol=1e-6
    )
    n_values = sum(y.size for y in ys)
    assert rescaled.log_likelihood([1e3 * y for y in ys], us) == pytest.approx(
        fit.log_likelihood(ys, us) - n_values * np.log(1e3), rel=1e-6
    )


def test_co_smoothing_predicts_held_out_channels_without_seeing_them():
    rng = np.random.default_rng(6)
    C = rng.standard_normal((10, 2))
    us, us_test = _random_walks(rng, 15), _random_walks(rng, 5)
    ys, ys_test = _simulate(rng, C, us), _simulate(rng, C, us_test)
    fit = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis()))
    held_out = [1, -1]
    predicted = np.concatenate(fit.co_smooth(ys_test, us_test, held_out=held_out))
    actual = np.concatenate(ys_test)[:, held_out]
    assert predicted.shape == actual.shape
    r2 = 1 - ((actual - predicted) ** 2).sum(0) / ((actual - actual.mean(0)) ** 2).sum(0)
    signal = (C[held_out] ** 2).sum(1)
    assert r2[np.argmax(signal)] > 0.4

    corrupted = [y.copy() for y in ys_test]
    for y in corrupted:
        y[:, held_out] = 1e6
    np.testing.assert_array_equal(
        predicted, np.concatenate(fit.co_smooth(corrupted, us_test, held_out=held_out))
    )
    with pytest.raises(ValueError, match="not all"):
        fit.co_smooth(ys_test, us_test, held_out=range(10))


def test_smooth_returns_one_entry_per_trial():
    rng = np.random.default_rng(8)
    us = [u[:n] for u, n in zip(_random_walks(rng, 3), (50, 1, 30))]
    ys = _simulate(rng, rng.standard_normal((5, 2)), us)
    fit = fit_clds(ys, us, config=CLDSConfig(2, PeriodicBasis(), max_iter=5))
    posterior = fit.smooth(ys, us)
    assert [m.shape for m in posterior.state_means] == [(50, 2), (1, 2), (30, 2)]
    assert [P.shape for P in posterior.state_covariances] == [(50, 2, 2), (1, 2, 2), (30, 2, 2)]
    alone = [fit.log_likelihood([y], [u]) for y, u in zip(ys, us)]
    np.testing.assert_allclose(posterior.log_likelihoods, alone, rtol=1e-9)


def test_seed_only_affects_prior_initialization():
    rng = np.random.default_rng(9)
    us = _random_walks(rng, 3)
    ys = _simulate(rng, rng.standard_normal((5, 2)), us)

    def first_value(init, seed):
        config = CLDSConfig(2, PeriodicBasis(), init=init, max_iter=1)
        return fit_clds(ys, us, config=config, seed=seed).log_posterior_trace[0]

    assert first_value("pca", 0) == first_value("pca", 1)
    assert first_value("prior", 0) == first_value("prior", 0)
    assert first_value("prior", 0) != first_value("prior", 1)


# ----------------------------------------------------------------------
# Validation, warnings and the Trial adapter
# ----------------------------------------------------------------------


def test_input_validation():
    config = CLDSConfig(2, PeriodicBasis())
    y, u = np.random.default_rng(0).standard_normal((20, 4)), np.zeros(20)
    with pytest.raises(ValueError, match="one array per trial"):
        fit_clds(y, u, config=config)
    with pytest.raises(ValueError, match="time bins"):
        fit_clds([y], [u[:-1]], config=config)
    with pytest.raises(ValueError, match="NaN"):
        fit_clds([np.full_like(y, np.nan)], [u], config=config)
    with pytest.raises(ValueError, match="covariate column"):
        fit_clds([y], [np.zeros((20, 2))], config=config)
    with pytest.raises(ValueError, match="exceeds"):
        fit_clds([y], [u], config=CLDSConfig(5, PeriodicBasis()))
    with pytest.raises(ValueError, match="do not vary"):
        fit_clds([np.zeros_like(y)], [u], config=config)
    fit = fit_clds([y], [u], config=CLDSConfig(2, PeriodicBasis(), max_iter=2))
    with pytest.raises(ValueError, match="observed channels"):
        fit.smooth([y[:, :3]], [u])


@pytest.mark.parametrize(
    "bad", [{"state_dim": 0}, {"observation_noise": "x"}, {"init": "x"}, {"max_iter": 0}, {"tol": 0}]
)
def test_config_validation(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        CLDSConfig(**{"state_dim": 2, "dynamics_basis": PeriodicBasis(), **bad})


def test_warns_when_condition_coordinates_are_ambiguous():
    rng = np.random.default_rng(0)
    us = [np.full(20, a) for a in (0.0, 1.0, 2.0)]
    ys = [rng.standard_normal((20, 4)) for _ in us]
    basis = PeriodicBasis(n_basis=3)
    with pytest.warns(UserWarning, match="constant within every trial"):
        fit_clds(ys, us, config=CLDSConfig(2, basis, emission_basis=basis, max_iter=1))


def test_arrays_from_trials_bins_spikes_and_samples_the_covariate():
    time = np.arange(0.0, 1.0 + 1e-9, 0.01)
    angle = np.mod(8.0 * time, TWO_PI)
    trains = [
        nspikeTrain(np.array([0.05, 0.06, 0.55]), name="1", minTime=0.0, maxTime=1.0),
        nspikeTrain(np.array([0.95]), name="2", minTime=0.0, maxTime=1.0),
    ]
    trial = Trial(
        SpikeTrainCollection(trains),
        CovariateCollection([Covariate(time, angle, "heading", "time", "s", "rad", ["heading"])]),
    )
    ys, us = clds_arrays_from_trials([trial], "heading", bin_size_s=0.1, transform="count")
    expected = np.zeros((10, 2))
    expected[0, 0], expected[5, 0], expected[9, 1] = 2, 1, 1
    np.testing.assert_array_equal(ys[0], expected)
    centres = 0.05 + 0.1 * np.arange(10)
    np.testing.assert_allclose(us[0][:, 0], np.mod(8.0 * centres, TWO_PI), atol=1e-9)
    rates, _ = clds_arrays_from_trials([trial], ["heading"], bin_size_s=0.1, transform="rate")
    np.testing.assert_allclose(rates[0], 10.0 * expected)
    with pytest.raises(ValueError, match="transform"):
        clds_arrays_from_trials([trial], "heading", bin_size_s=0.1, transform="x")
