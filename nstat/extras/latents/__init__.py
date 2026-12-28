"""Latent-variable models of population activity (Python-only).

- :mod:`~nstat.extras.latents.clds` -- conditionally linear dynamical systems
  (Geadah et al. 2025).  Needs only NumPy and SciPy.
- :mod:`~nstat.extras.latents.gpfa_bridge` -- Gaussian-Process Factor Analysis
  (Yu et al. 2009) via Elephant, installed with ``nstat-toolbox[latents]``.

Nothing in this subpackage is imported by ``nstat`` core.
"""
from __future__ import annotations

from nstat.extras.latents.clds import (
    CLDSConfig,
    CLDSPosterior,
    CLDSResult,
    ConstantBasis,
    IntervalBasis,
    PeriodicBasis,
    ProductBasis,
    clds_arrays_from_trials,
    fit_clds,
)
from nstat.extras.latents.gpfa_bridge import (
    GPFAConfig,
    GPFAResult,
    fit_gpfa,
)

__all__ = [
    "CLDSConfig",
    "CLDSPosterior",
    "CLDSResult",
    "ConstantBasis",
    "GPFAConfig",
    "GPFAResult",
    "IntervalBasis",
    "PeriodicBasis",
    "ProductBasis",
    "clds_arrays_from_trials",
    "fit_clds",
    "fit_gpfa",
]
