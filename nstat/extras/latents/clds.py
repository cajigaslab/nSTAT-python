r"""Conditionally linear dynamical systems (CLDS; Geadah et al. 2025).

A CLDS is a linear state-space model whose matrices vary smoothly with an
observed covariate :math:`u_t` such as head direction, reach angle, or time
in the trial:

.. math::

    x_{t+1} &= A(u_t) x_t + b(u_t) + \epsilon_t, \quad
        \epsilon_t \sim \mathcal{N}(0, Q) \\
    y_t &= C(u_t) x_t + d(u_t) + \omega_t, \quad
        \omega_t \sim \mathcal{N}(0, R)

Every entry of ``A``, ``b``, ``C``, ``d`` and the initial mean ``m`` has a
Gaussian-process prior over ``u``, written as a weighted sum of fixed basis
functions.  Given ``u`` the model is linear and Gaussian, so the E-step is an
exact Kalman smoother and the M-step is a set of ridge regressions; EM climbs
the log posterior of the weights.

With ``observation_model="poisson"`` the last line becomes
:math:`y_{tn} \sim \mathrm{Poisson}(\exp(c_n(u_t)^\top x_t + d_n(u_t)))` for
spike counts.  The state posterior is then approximated by the best Gaussian,
and EM climbs a lower bound on the log posterior.  This observation model is an
nSTAT addition; the paper treats Gaussian observations only.

Scope
-----
- :class:`CLDSConfig`, :func:`fit_clds`, :class:`CLDSResult`,
  :class:`CLDSPosterior` -- configuration, fit and results.
- :class:`PeriodicBasis`, :class:`IntervalBasis`, :class:`ProductBasis`,
  :class:`ConstantBasis` -- how parameters may vary with ``u``.
- :func:`clds_arrays_from_trials` -- bins :class:`nstat.trial.Trial` objects.

Needs only NumPy and SciPy.  CLDS has no MATLAB nSTAT counterpart.  This is an
independent implementation written from the paper, not from the authors' code.
Relative to the paper it corrects the sign of the bias block in the joint
update of ``A`` and ``b`` (Eqs. 19-20), which must be
:math:`+\Phi^\top\Phi`.

References
----------
Geadah V, Nejatbakhsh A, Lipshutz D, Pillow JW, Williams AH (2025). *Modeling
Neural Activity with Conditionally Linear Dynamical Systems.* NeurIPS 2025.
arXiv:2502.18347.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from nstat.extras.latents._gp_bases import (
    ConstantBasis,
    IntervalBasis,
    PeriodicBasis,
    ProductBasis,
)
from nstat.extras.latents._poisson_emissions import (
    expected_log_rates,
    poisson_e_step,
    update_poisson_weights,
)
from nstat.extras.latents._regression import (
    MIN_VARIANCE,
    ExpectedRegression,
    expected_gram,
    with_constant,
)
from nstat.extras.latents._tv_smoother import SmootherOutput, smooth_time_varying

if TYPE_CHECKING:
    from nstat.trial import Trial

_LARGE_REGRESSION = 500
# EM iterations of the Gaussian model that initializes a Poisson fit.
_WARM_START_ITERATIONS = 20


@dataclass(frozen=True)
class CLDSConfig:
    """Configuration for :func:`fit_clds`.

    Priors apply after the observations are divided by one overall scale, so
    the default unit prior scales are sensible in any units.

    Parameters
    ----------
    state_dim : int
        Number of latent dimensions.
    dynamics_basis : basis
        How ``A`` and ``b`` vary with the covariate.
    emission_basis : basis, optional
        How ``C`` (and ``d``) vary.  ``None`` keeps them constant.
    initial_basis : basis, optional
        How the mean of the first state varies.  ``None`` keeps it constant.
    emission_offset : bool, optional
        Fit ``d``.  By default ``False`` for Gaussian observations, as in the
        paper, and ``True`` for Poisson observations.
    observation_noise : {"diagonal", "full"}
        Structure of ``R``.  Not used for Poisson observations.
    observation_model : {"gaussian", "poisson"}
        ``"poisson"`` takes spike counts and models the log of the expected
        count per bin.
    init : {"pca", "prior"}
        ``"pca"`` regresses on principal-component scores and is
        deterministic.  ``"prior"`` draws the dynamics from their prior, as in
        the paper, and depends on ``seed``.
    max_iter : int
        Maximum number of EM iterations.
    tol : float
        Stop when the log posterior changes by less than ``tol`` times its
        magnitude.
    canonicalize : bool
        Report the fit in canonical state coordinates.  This leaves the
        likelihood unchanged.
    """

    state_dim: int
    dynamics_basis: object
    emission_basis: object | None = None
    initial_basis: object | None = None
    emission_offset: bool | None = None
    observation_noise: str = "diagonal"
    init: str = "pca"
    max_iter: int = 200
    tol: float = 1e-6
    canonicalize: bool = True
    observation_model: str = "gaussian"

    def __post_init__(self) -> None:
        if int(self.state_dim) < 1:
            raise ValueError(f"state_dim must be >= 1; got {self.state_dim}")
        if self.observation_noise not in ("diagonal", "full"):
            raise ValueError(
                "observation_noise must be 'diagonal' or 'full'; "
                f"got {self.observation_noise!r}"
            )
        if self.observation_model not in ("gaussian", "poisson"):
            raise ValueError(
                "observation_model must be 'gaussian' or 'poisson'; "
                f"got {self.observation_model!r}"
            )
        if self.init not in ("pca", "prior"):
            raise ValueError(f"init must be 'pca' or 'prior'; got {self.init!r}")
        if int(self.max_iter) < 1:
            raise ValueError(f"max_iter must be >= 1; got {self.max_iter}")
        if not float(self.tol) > 0:
            raise ValueError(f"tol must be > 0; got {self.tol}")
        if self.emission_offset is None:
            object.__setattr__(self, "emission_offset", self.observation_model == "poisson")
        for name in ("emission_basis", "initial_basis"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, ConstantBasis())


@dataclass(frozen=True)
class CLDSPosterior:
    """Smoothed states for a set of trials.

    Attributes
    ----------
    state_means : list of (T_k, D) ndarray
    state_covariances : list of (T_k, D, D) ndarray
    log_likelihoods : (K,) ndarray
        Marginal log-likelihood of each trial; for Poisson observations, a
        lower bound on it.
    """

    state_means: list[np.ndarray]
    state_covariances: list[np.ndarray]
    log_likelihoods: np.ndarray


@dataclass(frozen=True)
class _Data:
    """Trials padded to a common length."""

    y: np.ndarray  # (K, T, N), zero where padded
    u: np.ndarray  # (K, T, P), last value repeated where padded
    lengths: np.ndarray  # (K,)
    valid: np.ndarray  # (K, T) bool


@dataclass(frozen=True)
class _Params:
    """Weights have shape ``(n_basis, n_regressors, n_outputs)``."""

    dynamics: np.ndarray  # regressors (x, 1)
    emissions: np.ndarray  # regressors (x, 1), or (x,) without an offset
    initial: np.ndarray  # regressor (1,)
    Q: np.ndarray
    R: np.ndarray | None  # None for Poisson observations
    Q1: np.ndarray
    baseline: np.ndarray | None = None  # (N,) fixed log rates, Poisson only


@dataclass(frozen=True)
class _Features:
    """Basis features at every (padded) time step; ``initial`` at the first."""

    dynamics: np.ndarray
    emissions: np.ndarray
    initial: np.ndarray


# ----------------------------------------------------------------------
# Input handling
# ----------------------------------------------------------------------


def _as_trials(arrays: Sequence[np.ndarray], name: str) -> list[np.ndarray]:
    if isinstance(arrays, np.ndarray) and arrays.ndim < 3:
        raise ValueError(f"{name} must be a list with one array per trial")
    trials = []
    for k, array in enumerate(arrays):
        array = np.asarray(array, dtype=float)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError(f"{name}[{k}] must be 1-D or 2-D; got shape {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}[{k}] contains NaN or infinite values")
        trials.append(array)
    if not trials:
        raise ValueError(f"{name} is empty")
    if len({trial.shape[1] for trial in trials}) != 1:
        raise ValueError(f"every trial in {name} must have the same number of columns")
    return trials


def _pad(ys: Sequence[np.ndarray], us: Sequence[np.ndarray]) -> _Data:
    ys = _as_trials(ys, "ys")
    us = _as_trials(us, "us")
    if len(ys) != len(us):
        raise ValueError(f"ys has {len(ys)} trials but us has {len(us)}")
    lengths = np.array([len(y) for y in ys])
    for k, (y, u) in enumerate(zip(ys, us)):
        if len(y) != len(u):
            raise ValueError(f"trial {k}: ys has {len(y)} time bins but us has {len(u)}")
    if lengths.min() < 1:
        raise ValueError("every trial needs at least one time bin")
    n_steps = lengths.max()
    y_pad = np.zeros((len(ys), n_steps, ys[0].shape[1]))
    u_pad = np.empty((len(ys), n_steps, us[0].shape[1]))
    for k, (y, u) in enumerate(zip(ys, us)):
        y_pad[k, : len(y)] = y
        u_pad[k, : len(u)] = u
        u_pad[k, len(u) :] = u[-1]
    return _Data(y_pad, u_pad, lengths, np.arange(n_steps) < lengths[:, None])


def _require_counts(data: _Data) -> None:
    if np.any(data.y < 0) or np.any(data.y != np.round(data.y)):
        raise ValueError(
            "Poisson observations must be non-negative integer counts per bin; use "
            "observation_model='gaussian' for rates or transformed counts"
        )


def _evaluate_basis(basis, u: np.ndarray) -> np.ndarray:
    """Evaluate a basis on ``(..., P)`` covariates."""
    if basis.input_dim is not None and basis.input_dim != u.shape[-1]:
        raise ValueError(
            f"{type(basis).__name__} expects {basis.input_dim} covariate column(s); "
            f"us has {u.shape[-1]}"
        )
    return basis(u.reshape(-1, u.shape[-1])).reshape(*u.shape[:-1], -1)


def _featurize(config: CLDSConfig, u: np.ndarray) -> _Features:
    return _Features(
        dynamics=_evaluate_basis(config.dynamics_basis, u),
        emissions=_evaluate_basis(config.emission_basis, u),
        initial=_evaluate_basis(config.initial_basis, u[:, 0]),
    )


# ----------------------------------------------------------------------
# E-step
# ----------------------------------------------------------------------


def _dynamics_at(weights: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``A`` and ``b`` at each row of features."""
    values = np.swapaxes(np.tensordot(phi, weights, axes=1), -1, -2)
    return values[..., :-1], values[..., -1]


def _emission_potentials(
    weights: np.ndarray, R: np.ndarray, phi: np.ndarray, data: _Data, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """State potentials ``J``, ``h`` and per-trial constants of the likelihood.

    Works with products of basis weights so that no ``(time, neuron, state)``
    array is formed.
    """
    n_basis, n_regressors, n_outputs = weights.shape
    chol = np.linalg.cholesky(R)
    white_weights = np.linalg.solve(chol, weights.reshape(-1, n_outputs).T)
    white_y = np.linalg.solve(chol, data.y.reshape(-1, n_outputs).T).T
    white_y = white_y.reshape(data.y.shape)

    gram = (white_weights.T @ white_weights).reshape(
        n_basis, n_regressors, n_basis, n_regressors
    )
    precision = np.einsum("...a,...b,aibj->...ij", phi, phi, gram, optimize=True)
    projected = (white_y @ white_weights).reshape(*phi.shape, n_regressors)
    linear = np.einsum("...a,...ai->...i", phi, projected)

    J = precision[..., :dim, :dim]
    h = linear[..., :dim]
    quadratic = np.sum(white_y**2, axis=-1)
    if n_regressors > dim:  # emission offset
        h = h - precision[..., :dim, dim]
        quadratic = quadratic - 2.0 * linear[..., dim] + precision[..., dim, dim]
    J = J * data.valid[..., None, None]
    h = h * data.valid[..., None]
    per_bin = -0.5 * (n_outputs * np.log(2.0 * np.pi)) - np.sum(np.log(np.diag(chol)))
    constant = data.lengths * per_bin - 0.5 * np.sum(quadratic * data.valid, axis=1)
    return J, h, constant


def _emissions_at(
    weights: np.ndarray, phi: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """``C`` and ``d`` at each row of features; ``d`` is zero without an offset."""
    values = np.swapaxes(np.tensordot(phi, weights, axes=1), -1, -2)
    if values.shape[-1] > dim:
        return values[..., :dim], values[..., dim]
    return values, np.zeros(values.shape[:-1])


def _e_step(
    params: _Params,
    features: _Features,
    data: _Data,
    start: SmootherOutput | None = None,
) -> tuple[SmootherOutput, np.ndarray]:
    """Smoothed moments and the marginal log-likelihood of each trial.

    For Poisson observations the second value is a lower bound, and ``start``
    can hold the moments from the previous iteration.
    """
    dim = params.Q.shape[0]
    A, b = _dynamics_at(params.dynamics, features.dynamics)
    initial_mean = features.initial @ params.initial[:, 0, :]
    if params.baseline is not None:
        C, d = _emissions_at(params.emissions, features.emissions, dim)

        def smoother(J, h):
            return smooth_time_varying(A, b, params.Q, initial_mean, params.Q1, J, h)

        return poisson_e_step(smoother, C, params.baseline + d, data.y, data.valid, start)
    J, h, constant = _emission_potentials(
        params.emissions, params.R, features.emissions, data, dim
    )
    smoothed = smooth_time_varying(A, b, params.Q, initial_mean, params.Q1, J, h)
    return smoothed, constant + smoothed.log_normalizer


def _log_prior(params: _Params) -> float:
    return -0.5 * float(
        np.sum(params.dynamics**2) + np.sum(params.emissions**2) + np.sum(params.initial**2)
    )


# ----------------------------------------------------------------------
# M-step
# ----------------------------------------------------------------------


def _dynamics_regression(
    smoothed: SmootherOutput, second: np.ndarray, phi: np.ndarray, data: _Data
) -> ExpectedRegression | None:
    pairs = data.valid[:, 1:]
    if not pairs.any():
        return None
    now = smoothed.means[:, :-1][pairs]
    following = smoothed.means[:, 1:][pairs]
    phi = phi[:, :-1][pairs]
    dim = now.shape[1]
    now_1, second_1 = with_constant(now, second[:, :-1][pairs])
    # E[z_t x_{t+1}'], with z = (x, 1).
    lagged = now_1[:, :, None] * following[:, None, :]
    lagged[:, :dim] += np.swapaxes(smoothed.cross_covariances[pairs], 1, 2)
    cross = (phi.T @ lagged.reshape(len(now), -1)).reshape(-1, dim)
    return ExpectedRegression(
        gram=expected_gram(phi, second_1),
        cross=cross,
        target=second[:, 1:][pairs].sum(axis=0),
        count=len(now),
        shape=(phi.shape[1], dim + 1, dim),
    )


def _emission_regression(
    smoothed: SmootherOutput, second: np.ndarray, phi: np.ndarray, data: _Data, offset: bool
) -> ExpectedRegression:
    y = data.y[data.valid]
    phi = phi[data.valid]
    z, second_z = smoothed.means[data.valid], second[data.valid]
    if offset:
        z, second_z = with_constant(z, second_z)
    regressors = (phi[:, :, None] * z[:, None, :]).reshape(len(y), -1)
    return ExpectedRegression(
        gram=expected_gram(phi, second_z),
        cross=regressors.T @ y,
        target=y.T @ y,
        count=len(y),
        shape=(phi.shape[1], z.shape[1], y.shape[1]),
    )


def _initial_regression(
    smoothed: SmootherOutput, second: np.ndarray, phi: np.ndarray
) -> ExpectedRegression:
    return ExpectedRegression(
        gram=phi.T @ phi,
        cross=phi.T @ smoothed.means[:, 0],
        target=second[:, 0].sum(axis=0),
        count=len(phi),
        shape=(phi.shape[1], 1, second.shape[-1]),
    )


def _m_step(
    params: _Params,
    smoothed: SmootherOutput,
    features: _Features,
    data: _Data,
    config: CLDSConfig,
) -> _Params:
    """Update each set of weights, then the matching noise covariance."""
    means = smoothed.means
    second = smoothed.covariances + means[..., :, None] * means[..., None, :]

    dynamics, Q = params.dynamics, params.Q
    regression = _dynamics_regression(smoothed, second, features.dynamics, data)
    if regression is not None:
        dynamics = regression.solve(Q)
        Q = regression.residual_covariance(dynamics)

    R = params.R
    if params.baseline is not None:
        emissions = update_poisson_weights(
            params.emissions,
            params.baseline,
            features.emissions[data.valid],
            means[data.valid],
            smoothed.covariances[data.valid],
            data.y[data.valid],
            offset=config.emission_offset,
        )
    else:
        regression = _emission_regression(
            smoothed, second, features.emissions, data, config.emission_offset
        )
        emissions = regression.solve(R)
        R = regression.residual_covariance(
            emissions, diagonal=config.observation_noise == "diagonal"
        )

    regression = _initial_regression(smoothed, second, features.initial)
    initial = regression.solve(params.Q1)
    Q1 = regression.residual_covariance(initial)
    return _Params(dynamics, emissions, initial, Q, R, Q1, params.baseline)


# ----------------------------------------------------------------------
# Initialization and coordinates
# ----------------------------------------------------------------------


def _initialize(
    data: _Data, features: _Features, config: CLDSConfig, seed: int | None
) -> _Params:
    """Start from unit-variance principal-component scores."""
    dim = int(config.state_dim)
    y = data.y[data.valid]
    centre = y.mean(axis=0) if config.emission_offset else np.zeros(y.shape[1])
    _, singular, axes = np.linalg.svd(y - centre, full_matrices=False)
    if len(singular) < dim or singular[:dim].min() <= 1e-10 * singular[0]:
        raise ValueError(f"the observations have fewer than state_dim={dim} dimensions")
    loadings = axes[:dim].T * (singular[:dim] / np.sqrt(len(y)))

    scores = (data.y - centre) @ np.linalg.pinv(loadings).T
    zeros = np.zeros((*scores.shape, dim))
    as_if_smoothed = SmootherOutput(scores, zeros, zeros[:, 1:], np.zeros(len(scores)))
    n_regressors = dim + int(config.emission_offset)
    start = _Params(
        dynamics=np.zeros((features.dynamics.shape[-1], dim + 1, dim)),
        emissions=np.zeros((features.emissions.shape[-1], n_regressors, y.shape[1])),
        initial=np.zeros((features.initial.shape[-1], 1, dim)),
        Q=np.eye(dim),
        R=np.eye(y.shape[1]),
        Q1=np.eye(dim),
    )
    params = _m_step(start, as_if_smoothed, features, data, config)
    dynamics, Q = params.dynamics, params.Q
    if config.init == "prior":
        dynamics = np.random.default_rng(seed).standard_normal(dynamics.shape)
        Q = np.eye(dim)
    # The scores fit the leading components exactly, so start R from the
    # residual plus a share of the total variance.
    R = params.R + np.diag(0.1 * y.var(axis=0) + MIN_VARIANCE)
    return _Params(dynamics, params.emissions, params.initial, Q, R, np.eye(dim))


def _initialize_poisson(
    data: _Data, features: _Features, config: CLDSConfig, seed: int | None
) -> _Params:
    """Start from a brief Gaussian fit to Pearson residuals.

    Around the mean count ``m``, ``(y - m) / sqrt(m)`` has unit noise variance
    and is linear in the log rate with slope ``sqrt(m)``.
    """
    counts = data.y[data.valid]
    # The added half count keeps silent channels finite.
    mean = (counts.sum(axis=0) + 0.5) / len(counts)
    residuals = (data.y - mean) / np.sqrt(mean) * data.valid[..., None]
    data = replace(data, y=residuals)
    config = replace(config, observation_model="gaussian", observation_noise="diagonal")
    params = _initialize(data, features, config, seed)
    for _ in range(_WARM_START_ITERATIONS):
        smoothed, _ = _e_step(params, features, data)
        params = _m_step(params, smoothed, features, data, config)
    return replace(
        params,
        emissions=params.emissions / np.sqrt(mean),
        R=None,
        baseline=np.log(mean),
    )


def _change_coordinates(params: _Params, T: np.ndarray) -> _Params:
    """Re-express the model in the state coordinates ``T x``."""
    dim = len(T)
    T_inv = np.linalg.inv(T)
    dynamics = params.dynamics @ T.T
    dynamics[:, :dim] = T_inv.T @ dynamics[:, :dim]
    emissions = params.emissions.copy()
    emissions[:, :dim] = T_inv.T @ emissions[:, :dim]
    Q, Q1 = (T @ S @ T.T for S in (params.Q, params.Q1))
    return replace(
        params,
        dynamics=dynamics,
        emissions=emissions,
        initial=params.initial @ T.T,
        Q=0.5 * (Q + Q.T),
        Q1=0.5 * (Q1 + Q1.T),
    )


def _canonical_transform(
    params: _Params, smoothed: SmootherOutput, features: _Features, data: _Data
) -> np.ndarray:
    """Coordinates with unit state second moment and orthogonal emissions.

    Same convention as ``nstat.extras.em.dynamax_bridge``: whiten the average
    state second moment, rotate so that the emission columns are orthogonal in
    decreasing order of size, then make the largest entry of each positive.
    """
    dim = params.Q.shape[0]
    means = smoothed.means[data.valid]
    moment = (smoothed.covariances[data.valid].sum(axis=0) + means.T @ means) / len(means)
    values, vectors = np.linalg.eigh(moment)
    whiten = (vectors / np.sqrt(values)) @ vectors.T
    unwhiten = (vectors * np.sqrt(values)) @ vectors.T
    loadings = np.swapaxes(params.emissions[:, :dim], 1, 2) @ unwhiten
    # Average C(u)'C(u) over the data.
    phi = features.emissions[data.valid]
    gram = np.einsum(
        "ab,ani,bnj->ij", phi.T @ phi, loadings, loadings, optimize=True
    ) / len(phi)
    rotation = np.linalg.eigh(gram)[1][:, ::-1]
    average = np.tensordot(phi.mean(axis=0), loadings, axes=1) @ rotation
    largest = average[np.argmax(np.abs(average), axis=0), np.arange(dim)]
    return (np.where(largest < 0, -1.0, 1.0) * rotation).T @ whiten


# ----------------------------------------------------------------------
# Public result and entry point
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class CLDSResult:
    """Fitted CLDS.

    State coordinates are arbitrary, as in any linear state-space model.
    :meth:`eigenvalues`, :meth:`log_likelihood` and predictions of the
    observations do not depend on them; ``A``, ``C`` and fixed points do.

    Attributes
    ----------
    config : CLDSConfig
    dynamics_weights : (L, D + 1, D) ndarray
        Basis weights of ``A'`` stacked on ``b'``.
    emission_weights : (L_c, D or D + 1, N) ndarray
        Basis weights of ``C'``, stacked on ``d'`` when an offset is fitted.
    initial_weights : (L_m, 1, D) ndarray
    dynamics_covariance, observation_covariance, initial_covariance : ndarray
        ``Q``, ``R`` and the covariance of the first state.  ``R`` is ``None``
        for Poisson observations.
    log_posterior_trace : (n_iter,) ndarray
        Log posterior of the weights, up to a constant, at the start of each
        iteration.  Refers to the scaled observations and to the coordinates
        used during fitting.  A lower bound for Poisson observations.
    n_iter : int
    converged : bool
        ``False`` if EM stopped at ``max_iter``.
    emission_baseline : (N,) ndarray or None
        For Poisson observations, the log of each channel's mean count, which
        ``C(u) x + d(u)`` modulates.  :meth:`emissions` includes it in ``d``.
    """

    config: CLDSConfig
    dynamics_weights: np.ndarray
    emission_weights: np.ndarray
    initial_weights: np.ndarray
    dynamics_covariance: np.ndarray
    observation_covariance: np.ndarray | None
    initial_covariance: np.ndarray
    log_posterior_trace: np.ndarray
    n_iter: int
    converged: bool
    emission_baseline: np.ndarray | None = None

    @property
    def _params(self) -> _Params:
        return _Params(
            self.dynamics_weights,
            self.emission_weights,
            self.initial_weights,
            self.dynamics_covariance,
            self.observation_covariance,
            self.initial_covariance,
            self.emission_baseline,
        )

    @staticmethod
    def _grid(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return u.reshape(-1, 1) if u.ndim <= 1 else u

    def dynamics(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``A(u)`` as ``(G, D, D)`` and ``b(u)`` as ``(G, D)``."""
        phi = _evaluate_basis(self.config.dynamics_basis, self._grid(u))
        return _dynamics_at(self.dynamics_weights, phi)

    def emissions(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``C(u)`` as ``(G, N, D)`` and ``d(u)`` as ``(G, N)``."""
        phi = _evaluate_basis(self.config.emission_basis, self._grid(u))
        C, d = _emissions_at(self.emission_weights, phi, self.config.state_dim)
        return C, d if self.emission_baseline is None else d + self.emission_baseline

    def eigenvalues(self, u: np.ndarray) -> np.ndarray:
        """Eigenvalues of ``A(u)``, largest magnitude first, ``(G, D)``."""
        values = np.linalg.eigvals(self.dynamics(u)[0])
        order = np.argsort(-np.abs(values), axis=1, kind="stable")
        return np.take_along_axis(values, order, axis=1)

    def fixed_points(self, u: np.ndarray) -> np.ndarray:
        """States with ``x = A(u) x + b(u)``, ``(G, D)``.

        A fixed point attracts only where every eigenvalue of ``A(u)`` has
        magnitude below one.
        """
        A, b = self.dynamics(u)
        return np.linalg.solve(np.eye(A.shape[-1]) - A, b[..., None])[..., 0]

    def _prepare(self, ys, us) -> tuple[_Data, _Features]:
        data = _pad(ys, us)
        n_outputs = self.emission_weights.shape[-1]
        if data.y.shape[-1] != n_outputs:
            raise ValueError(
                f"the model has {n_outputs} observed channels; ys has {data.y.shape[-1]}"
            )
        if self.emission_baseline is not None:
            _require_counts(data)
        return data, _featurize(self.config, data.u)

    def smooth(self, ys: Sequence[np.ndarray], us: Sequence[np.ndarray]) -> CLDSPosterior:
        """Posterior over the states given all observations of each trial."""
        data, features = self._prepare(ys, us)
        smoothed, log_likelihoods = _e_step(self._params, features, data)
        return CLDSPosterior(
            state_means=[m[:n] for m, n in zip(smoothed.means, data.lengths)],
            state_covariances=[P[:n] for P, n in zip(smoothed.covariances, data.lengths)],
            log_likelihoods=log_likelihoods,
        )

    def log_likelihood(self, ys: Sequence[np.ndarray], us: Sequence[np.ndarray]) -> float:
        """Marginal log-likelihood summed over trials.

        For Poisson observations this is a lower bound, which can be compared
        between models but not with a Gaussian model's value.
        """
        return float(np.sum(self.smooth(ys, us).log_likelihoods))

    def co_smooth(
        self,
        ys: Sequence[np.ndarray],
        us: Sequence[np.ndarray],
        held_out: Sequence[int],
    ) -> list[np.ndarray]:
        """Predict some channels from the others.

        Parameters
        ----------
        ys, us
            Trials with every channel present.  Held-out values are not used.
        held_out : sequence of int
            Channels to predict (0-based).

        Returns
        -------
        list of (T_k, len(held_out)) ndarray
            Expected observations; for Poisson observations, expected counts.
        """
        data, features = self._prepare(ys, us)
        n_outputs = data.y.shape[-1]
        held_out = np.arange(n_outputs)[np.atleast_1d(np.asarray(held_out, dtype=int))]
        kept = np.setdiff1d(np.arange(n_outputs), held_out)
        if len(held_out) == 0 or len(kept) == 0:
            raise ValueError("held_out must select some, but not all, channels")
        params = self._params
        data_kept = replace(data, y=data.y[..., kept])
        if params.baseline is not None:
            reduced = replace(
                params,
                emissions=params.emissions[..., kept],
                baseline=params.baseline[kept],
            )
            smoothed, _ = _e_step(reduced, features, data_kept)
            C, d = _emissions_at(
                params.emissions[..., held_out], features.emissions, params.Q.shape[0]
            )
            _, log_rates = expected_log_rates(
                C, params.baseline[held_out] + d, smoothed.means, smoothed.covariances
            )
            return [np.exp(rates[:n]) for rates, n in zip(log_rates, data.lengths)]
        R_kept = params.R[np.ix_(kept, kept)]
        reduced = replace(params, emissions=params.emissions[..., kept], R=R_kept)
        smoothed, _ = _e_step(reduced, features, data_kept)
        noise_weights = np.linalg.solve(R_kept, params.R[np.ix_(kept, held_out)])
        predictions = []
        for k, n in enumerate(data.lengths):
            C, d = self.emissions(data.u[k, :n])
            mean = (C @ smoothed.means[k, :n, :, None])[..., 0] + d
            residual = data.y[k, :n][:, kept] - mean[:, kept]
            predictions.append(mean[:, held_out] + residual @ noise_weights)
        return predictions


def fit_clds(
    ys: Sequence[np.ndarray],
    us: Sequence[np.ndarray],
    *,
    config: CLDSConfig,
    seed: int | None = 0,
) -> CLDSResult:
    """Fit a CLDS by expectation-maximization.

    Parameters
    ----------
    ys : sequence of (T_k, N) ndarray
        Observations, one array per trial.  Trials may differ in length.
        For the Gaussian model, values should be roughly Gaussian, such as
        smoothed firing rates, square-root counts or LFP features.  For the
        Poisson model they must be spike counts.
    us : sequence of (T_k,) or (T_k, P) ndarray
        Covariate at each time bin.  ``us[k][t]`` sets the emissions at ``t``
        and the dynamics from ``t`` to ``t + 1``.
    config : CLDSConfig
    seed : int, optional
        Used only when ``config.init == "prior"``.

    Returns
    -------
    CLDSResult

    Notes
    -----
    EM finds a local maximum.  Compare ``init="pca"`` with a few seeds of
    ``init="prior"``, and choose length-scales and ``state_dim`` on held-out
    trials.
    """
    data = _pad(ys, us)
    if config.state_dim > data.y.shape[-1]:
        raise ValueError(
            f"state_dim={config.state_dim} exceeds the {data.y.shape[-1]} observed channels"
        )
    features = _featurize(config, data.u)
    _warn_about_configuration(config, data, features)

    poisson = config.observation_model == "poisson"
    observed = data.y[data.valid]
    centre = observed.mean(axis=0) if config.emission_offset else 0.0
    unit = float(np.sqrt(np.mean((observed - centre) ** 2)))
    if unit == 0:
        raise ValueError("the observations do not vary")
    if poisson:
        _require_counts(data)
        unit = 1.0
    scaled = replace(data, y=data.y / unit)

    initialize = _initialize_poisson if poisson else _initialize
    params = initialize(scaled, features, config, seed)
    smoothed = None
    trace: list[float] = []
    converged = False
    for _ in range(int(config.max_iter)):
        smoothed, log_likelihoods = _e_step(params, features, scaled, smoothed)
        trace.append(float(np.sum(log_likelihoods)) + _log_prior(params))
        if len(trace) > 1 and abs(trace[-1] - trace[-2]) < config.tol * abs(trace[-1]):
            converged = True
            break
        params = _m_step(params, smoothed, features, scaled, config)

    if config.canonicalize:
        smoothed, _ = _e_step(params, features, scaled, smoothed)
        params = _change_coordinates(
            params, _canonical_transform(params, smoothed, features, scaled)
        )
    return CLDSResult(
        config=config,
        dynamics_weights=params.dynamics,
        emission_weights=params.emissions * unit,
        initial_weights=params.initial,
        dynamics_covariance=params.Q,
        observation_covariance=None if poisson else params.R * unit**2,
        initial_covariance=params.Q1,
        log_posterior_trace=np.asarray(trace),
        n_iter=len(trace),
        converged=converged,
        emission_baseline=params.baseline,
    )


def _warn_about_configuration(config: CLDSConfig, data: _Data, features: _Features) -> None:
    constant_within_trials = np.all(data.u == data.u[:, :1])
    if (
        config.emission_basis.size > 1
        and constant_within_trials
        and len(np.unique(data.u[:, 0], axis=0)) > 1
    ):
        warnings.warn(
            "The covariate is constant within every trial and C varies with it, so "
            "the state coordinates can differ between conditions without changing "
            "the fit. A(u), C(u) and fixed points are then not comparable across "
            "conditions; use emission_basis=None for a shared C.",
            UserWarning,
            stacklevel=3,
        )
    size = features.dynamics.shape[-1] * (config.state_dim + 1)
    if size > _LARGE_REGRESSION:
        warnings.warn(
            f"The dynamics have {size} weights per state dimension; each EM iteration "
            "costs the cube of this. Consider a longer length-scale or fewer features.",
            UserWarning,
            stacklevel=3,
        )


# ----------------------------------------------------------------------
# nSTAT adapter
# ----------------------------------------------------------------------


def clds_arrays_from_trials(
    trials: Sequence[Trial],
    covariate: str | Sequence[str],
    *,
    bin_size_s: float,
    transform: str = "sqrt",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Bin nSTAT trials into the ``(ys, us)`` lists that :func:`fit_clds` takes.

    Parameters
    ----------
    trials : sequence of Trial
        Each with the same neurons in the same order.
    covariate : str or sequence of str
        Name of one covariate, or several to stack as columns.
    bin_size_s : float
        Bin width in seconds.  A final partial bin is dropped.
    transform : {"sqrt", "rate", "count"}
        Square-root counts (closest to constant noise variance), counts per
        second, or raw counts.  Use ``"count"`` with
        ``observation_model="poisson"``.

    Notes
    -----
    The covariate is taken at the sample nearest each bin centre and never
    averaged, so angles that wrap are safe.
    """
    if transform not in ("sqrt", "rate", "count"):
        raise ValueError(
            f"transform must be 'sqrt', 'rate' or 'count'; got {transform!r}"
        )
    if not float(bin_size_s) > 0:
        raise ValueError(f"bin_size_s must be > 0; got {bin_size_s}")
    names = [covariate] if isinstance(covariate, str) else list(covariate)
    ys, us = [], []
    for trial in trials:
        start, stop = float(trial.minTime), float(trial.maxTime)
        n_bins = int(np.floor((stop - start) / bin_size_s + 1e-9))
        if n_bins < 1:
            raise ValueError("a trial is shorter than one bin")
        edges = start + bin_size_s * np.arange(n_bins + 1)
        counts = np.column_stack(
            [
                np.histogram(np.asarray(train.spikeTimes, dtype=float), edges)[0]
                for train in trial.nspikeColl
            ]
        ).astype(float)
        if transform == "sqrt":
            counts = np.sqrt(counts)
        elif transform == "rate":
            counts = counts / bin_size_s
        ys.append(counts)

        centres = edges[:-1] + 0.5 * bin_size_s
        columns = []
        for name in names:
            signal = trial.covarColl.getCov(name)
            time = np.asarray(signal.time, dtype=float).reshape(-1)
            values = np.asarray(signal.data, dtype=float).reshape(len(time), -1)
            after = np.clip(np.searchsorted(time, centres), 1, len(time) - 1)
            before = after - 1
            nearest = np.where(
                centres - time[before] <= time[after] - centres, before, after
            )
            columns.append(values[nearest])
        us.append(np.hstack(columns))
    return ys, us


__all__ = [
    "CLDSConfig",
    "CLDSPosterior",
    "CLDSResult",
    "ConstantBasis",
    "IntervalBasis",
    "PeriodicBasis",
    "ProductBasis",
    "clds_arrays_from_trials",
    "fit_clds",
]
