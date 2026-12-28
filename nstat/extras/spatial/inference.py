r"""Minimum-contrast estimation for spatial cluster Cox processes.

Implements the minimum-contrast (MC) estimator of Diggle (2013) §6.2.1
for fitting closed-form pair correlations to the empirical SOIRS
:math:`\hat g(r)` returned by
:func:`nstat.extras.spatial.spatial_gof.pair_correlation`.

The MC objective is

.. math::

    S(\theta) = \int_{r_{\min}}^{r_{\max}}
        \Bigl[\hat g(r)^q - g(r;\theta)^q\Bigr]^2 \, dr,

with :math:`q = 0.25` the default contrast power (Diggle 2013 §6.2.1;
Møller-Waagepetersen 2003 §4.2).  The integral is evaluated by
Simpson's rule over the lag grid, NaN samples (typical of the
``"border"`` edge correction at small ``r``) are dropped, and the
search is run with SciPy's bounded L-BFGS-B.

Convenience wrappers :func:`fit_thomas` and :func:`fit_matern_cluster`
plug in the closed-form pair correlations from
:mod:`~nstat.extras.spatial.cluster_cox` and return a
:class:`MinContrastResult`.

References
----------
- Diggle, P. J. (2013). *Statistical Analysis of Spatial and
  Spatio-Temporal Point Patterns* (3rd ed.). CRC §6.2.1.
- Møller, J. & Waagepetersen, R. P. (2003). *Statistical Inference and
  Simulation for Spatial Point Processes.* Chapman & Hall §4.2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import minimize

from nstat.extras.spatial.cluster_cox import (
    matern_cluster_pair_correlation,
    thomas_pair_correlation,
)
from nstat.extras.spatial.spatial_gof import pair_correlation


@dataclass(frozen=True)
class MinContrastResult:
    r"""Output of a minimum-contrast estimator.

    Attributes
    ----------
    theta_hat
        Parameter estimate (1-D ndarray).
    objective_value
        Final value of :math:`S(\theta)` at ``theta_hat``.
    g_model_at_theta
        Model :math:`g(r; \hat\theta)` evaluated on the lag grid.
    n_iter
        Optimizer iteration count (0 if optimization did not run).
    success
        ``True`` when the optimizer converged AND the empirical curve
        had enough finite samples (>=4 after NaN filtering).
    message
        Human-readable status string.
    """
    theta_hat: np.ndarray
    objective_value: float
    g_model_at_theta: np.ndarray
    n_iter: int
    success: bool
    message: str


def min_contrast_estimator(
    g_emp: np.ndarray,
    g_model_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    r_grid: np.ndarray,
    theta0: np.ndarray,
    *,
    bounds: list[tuple[float | None, float | None]] | None = None,
    q: float = 0.25,
) -> MinContrastResult:
    r"""Diggle (2013) minimum-contrast estimator.

    Minimises

    .. math::

        S(\theta) = \int \bigl[\hat g(r)^q - g(r; \theta)^q\bigr]^2 \, dr

    over a closed-form pair-correlation model ``g_model_fn(r, theta)``.
    Samples where either ``g_emp(r)`` or the model evaluates to NaN are
    dropped before integration; if fewer than 4 samples remain the
    optimisation is skipped and ``success=False`` is returned.

    Parameters
    ----------
    g_emp
        Empirical pair correlation aligned with ``r_grid``.
    g_model_fn
        Callable ``(r, theta) -> g(r; theta)`` returning an array
        aligned with ``r``.
    r_grid
        1-D lag grid (strictly increasing).
    theta0
        1-D initial parameter vector.
    bounds
        L-BFGS-B box bounds, ``[(lo, hi), ...]``; ``None`` for
        unconstrained.
    q
        Contrast power (default 0.25; Diggle 2013 §6.2.1).

    Returns
    -------
    MinContrastResult
    """
    if q <= 0:
        raise ValueError(f"q must be positive; got {q}")
    g_emp = np.asarray(g_emp, dtype=float).ravel()
    r_grid = np.asarray(r_grid, dtype=float).ravel()
    theta0_arr = np.asarray(theta0, dtype=float)
    if theta0_arr.ndim != 1:
        raise ValueError(
            f"theta0 must be 1-D; got shape {theta0_arr.shape}"
        )
    theta0 = theta0_arr
    if g_emp.shape != r_grid.shape:
        raise ValueError(
            f"g_emp shape {g_emp.shape} must match r_grid shape {r_grid.shape}"
        )

    # Build a closure that returns S(theta) on the finite, non-negative
    # subset of (r, g_emp).  Samples where g_emp <= 0 cannot be raised
    # to a fractional power; they are also dropped.
    def _objective(theta: np.ndarray) -> float:
        g_mod = np.asarray(g_model_fn(r_grid, theta), dtype=float).ravel()
        finite = (
            np.isfinite(g_emp)
            & np.isfinite(g_mod)
            & (g_emp > 0.0)
            & (g_mod > 0.0)
        )
        if finite.sum() < 4:
            return np.inf
        r = r_grid[finite]
        e = g_emp[finite] ** q - g_mod[finite] ** q
        return float(simpson(e**2, x=r))

    # Pre-flight: confirm we have enough finite samples at theta0 to
    # run the optimiser at all.
    g_mod0 = np.asarray(g_model_fn(r_grid, theta0), dtype=float).ravel()
    finite0 = (
        np.isfinite(g_emp)
        & np.isfinite(g_mod0)
        & (g_emp > 0.0)
        & (g_mod0 > 0.0)
    )
    if finite0.sum() < 4:
        return MinContrastResult(
            theta_hat=np.asarray(theta0, dtype=float).copy(),
            objective_value=float("inf"),
            g_model_at_theta=g_mod0,
            n_iter=0,
            success=False,
            message=(
                f"too few finite (g_emp, g_model) samples ({int(finite0.sum())}) "
                "after filtering; optimisation skipped"
            ),
        )

    # The contrast is typically 1e-3 or smaller, so on its raw scale L-BFGS-B's
    # absolute gradient tolerance (1e-5) is met almost anywhere.  Minimise it
    # relative to the contrast of complete spatial randomness (g = 1); the
    # raw value is reported.
    usable = np.isfinite(g_emp) & (g_emp > 0.0)
    scale = float(simpson((g_emp[usable] ** q - 1.0) ** 2, x=r_grid[usable]))
    if not (np.isfinite(scale) and scale > 0.0):
        scale = 1.0

    # Parameters can differ by orders of magnitude (a cluster scale of 0.02
    # against 30 parents per unit area), so optimise them in units of theta0.
    unit = np.where(theta0 != 0.0, np.abs(theta0), 1.0)
    unit_bounds = None
    if bounds is not None:
        unit_bounds = [
            (None if lo is None else lo / u, None if hi is None else hi / u)
            for (lo, hi), u in zip(bounds, unit)
        ]

    try:
        res = minimize(
            lambda x: _objective(x * unit) / scale,
            theta0 / unit,
            method="L-BFGS-B",
            bounds=unit_bounds,
        )
    except Exception as exc:  # pragma: no cover - defensive
        g_mod_final = np.asarray(
            g_model_fn(r_grid, theta0), dtype=float
        ).ravel()
        return MinContrastResult(
            theta_hat=np.asarray(theta0, dtype=float).copy(),
            objective_value=float("inf"),
            g_model_at_theta=g_mod_final,
            n_iter=0,
            success=False,
            message=f"optimizer raised: {exc!r}",
        )

    theta_hat = np.asarray(res.x, dtype=float) * unit
    g_mod_final = np.asarray(g_model_fn(r_grid, theta_hat), dtype=float).ravel()
    return MinContrastResult(
        theta_hat=theta_hat,
        objective_value=float(res.fun) * scale,
        g_model_at_theta=g_mod_final,
        n_iter=int(res.nit),
        success=bool(res.success),
        message=str(res.message),
    )


# ----------------------------------------------------------------------
# Convenience wrappers — Thomas / Matérn-cluster
# ----------------------------------------------------------------------


def _domain_extent(domain: tuple[tuple[float, float], tuple[float, float]]):
    """Return ``(xmin, xmax, ymin, ymax, area, diam)`` from a 2-tuple-of-2-tuples."""
    if not (
        isinstance(domain, tuple)
        and len(domain) == 2
        and all(isinstance(d, tuple) and len(d) == 2 for d in domain)
    ):
        raise ValueError(
            "domain must be ((xmin, xmax), (ymin, ymax)); got "
            f"{domain!r}"
        )
    (xmin, xmax), (ymin, ymax) = domain
    area = float((xmax - xmin) * (ymax - ymin))
    diam = float(np.hypot(xmax - xmin, ymax - ymin))
    return float(xmin), float(xmax), float(ymin), float(ymax), area, diam


def _empirical_pair_correlation(
    points: np.ndarray,
    domain: tuple[tuple[float, float], tuple[float, float]],
    r_grid: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Estimate ``lambda_hat = n / area`` and return ``(g_emp, lambda_hat)``.

    The SOIRS estimator is honest under SOIRS — homogeneous limit is fine
    here because the cluster processes have constant mean intensity.  We
    use ``edge_correction="border"`` (Baddeley-Rubak-Turner 2015 §7.4),
    matching the architect's brief; it returns ``NaN`` at radii where no
    event has boundary-distance >= r, which the min-contrast NaN filter
    drops automatically.
    """
    pts = np.asarray(points, dtype=float)
    _, _, _, _, area, _ = _domain_extent(domain)
    if area <= 0:
        raise ValueError(f"domain area must be positive; got {area}")
    n = pts.shape[0]
    if n < 2:
        raise ValueError(
            f"need at least 2 points to estimate g(r); got {n}"
        )
    lam = float(n) / area
    lam_arr = np.full(n, lam, dtype=float)
    g_emp = pair_correlation(
        pts, lam_arr, r_grid, domain=domain, edge_correction="border"
    )
    return np.asarray(g_emp, dtype=float), lam


def _scan_start(
    g_emp: np.ndarray,
    g_model_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    r_grid: np.ndarray,
    diam: float,
    area: float,
    n_points: int,
    q: float = 0.25,
) -> np.ndarray:
    """Default ``(scale, intensity_parent)`` start: best point of a log grid.

    The contrast surface has a nearly flat region at large cluster scales
    where L-BFGS-B stops and still reports success, so one fixed start is
    not safe.  The grid spans cluster scales of 0.2% to 25% of the window
    diagonal, and parent counts from 1 to ``n_points`` in the window.
    """
    best, best_value = np.array([0.1 * diam, 10.0], dtype=float), np.inf
    usable = np.isfinite(g_emp) & (g_emp > 0.0)
    if usable.sum() < 4:
        return best
    r, target = r_grid[usable], g_emp[usable] ** q
    for scale in np.geomspace(0.002 * diam, 0.25 * diam, 25):
        for lam_p in np.geomspace(1.0, max(n_points, 2), 25) / area:
            theta = np.array([scale, lam_p])
            value = float(simpson((target - g_model_fn(r, theta) ** q) ** 2, x=r))
            if value < best_value:
                best, best_value = theta, value
    return best


def fit_thomas(
    points: np.ndarray,
    domain: tuple[tuple[float, float], tuple[float, float]],
    r_grid: np.ndarray,
    theta0: tuple[float, float] | np.ndarray | None = None,
    *,
    grid_search_fallback: bool = False,  # noqa: ARG001 (kept for compatibility)
) -> MinContrastResult:
    r"""Fit a :class:`~.cluster_cox.ThomasProcess` by minimum contrast.

    Estimates ``(sigma, intensity_parent)`` from a pattern by matching
    the SOIRS empirical pair correlation to the closed-form Thomas
    :func:`~.cluster_cox.thomas_pair_correlation`.  ``mu_offspring``
    does not enter :math:`g(r)` and is therefore not estimable from
    second-order statistics alone — recover it post-hoc from
    :math:`\hat\mu = n / (\hat\lambda_p\,|W|)`.

    Parameters
    ----------
    points
        ``(n, 2)`` observed pattern.
    domain
        ``((xmin, xmax), (ymin, ymax))``.
    r_grid
        1-D lag grid.
    theta0
        Optional initial ``(sigma, intensity_parent)``.  Default: the best
        point of a coarse log-spaced grid scan of the contrast.
    grid_search_fallback
        Unused; kept so existing callers do not break.  The grid scan
        always runs when ``theta0`` is omitted.

    Returns
    -------
    MinContrastResult
        ``theta_hat = (sigma_hat, lambda_p_hat)``.
    """
    pts = np.asarray(points, dtype=float)
    r_grid = np.asarray(r_grid, dtype=float).ravel()
    _, _, _, _, area, diam = _domain_extent(domain)
    g_emp, _ = _empirical_pair_correlation(pts, domain, r_grid)

    if theta0 is not None:
        theta0 = np.asarray(theta0, dtype=float).ravel()
        if theta0.shape != (2,):
            raise ValueError(
                f"theta0 must have shape (2,); got {theta0.shape}"
            )

    bounds: list[tuple[float | None, float | None]] = [
        (1e-6, None),  # sigma > 0
        (1e-3, None),  # intensity_parent > 0
    ]

    def _g_thomas(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        sigma, lam_p = float(theta[0]), float(theta[1])
        if sigma <= 0 or lam_p <= 0:
            return np.full_like(r, np.nan, dtype=float)
        return thomas_pair_correlation(r, sigma, lam_p, 1.0)

    if theta0 is None:
        theta0 = _scan_start(g_emp, _g_thomas, r_grid, diam, area, pts.shape[0])

    return min_contrast_estimator(
        g_emp,
        _g_thomas,
        r_grid,
        theta0,
        bounds=bounds,
    )


def fit_matern_cluster(
    points: np.ndarray,
    domain: tuple[tuple[float, float], tuple[float, float]],
    r_grid: np.ndarray,
    theta0: tuple[float, float] | np.ndarray | None = None,
    *,
    grid_search_fallback: bool = False,  # noqa: ARG001 (kept for compatibility)
) -> MinContrastResult:
    r"""Fit a :class:`~.cluster_cox.MaternClusterProcess` by minimum contrast.

    Estimates ``(radius, intensity_parent)``; see :func:`fit_thomas` for
    the ``mu_offspring`` caveat.

    Default ``theta0``: best point of a coarse grid scan, as in
    :func:`fit_thomas`; bounds
    ``[(1e-6, None), (1e-3, None)]``.
    """
    pts = np.asarray(points, dtype=float)
    r_grid = np.asarray(r_grid, dtype=float).ravel()
    _, _, _, _, area, diam = _domain_extent(domain)
    g_emp, _ = _empirical_pair_correlation(pts, domain, r_grid)

    if theta0 is not None:
        theta0 = np.asarray(theta0, dtype=float).ravel()
        if theta0.shape != (2,):
            raise ValueError(
                f"theta0 must have shape (2,); got {theta0.shape}"
            )

    bounds: list[tuple[float | None, float | None]] = [
        (1e-6, None),  # radius > 0
        (1e-3, None),  # intensity_parent > 0
    ]

    def _g_matern(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
        radius, lam_p = float(theta[0]), float(theta[1])
        if radius <= 0 or lam_p <= 0:
            return np.full_like(r, np.nan, dtype=float)
        return matern_cluster_pair_correlation(r, radius, lam_p, 1.0)

    if theta0 is None:
        theta0 = _scan_start(g_emp, _g_matern, r_grid, diam, area, pts.shape[0])

    return min_contrast_estimator(
        g_emp,
        _g_matern,
        r_grid,
        theta0,
        bounds=bounds,
    )


__all__ = [
    "MinContrastResult",
    "min_contrast_estimator",
    "fit_thomas",
    "fit_matern_cluster",
]
