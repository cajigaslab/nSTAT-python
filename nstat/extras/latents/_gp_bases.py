r"""Finite basis expansions of Gaussian-process priors.

Each basis maps a covariate ``u`` to features ``phi(u)`` such that a function
``f(u) = sum_l w_l phi_l(u)`` with independent standard-normal weights ``w_l``
is a draw from (an approximation to) a zero-mean Gaussian process with a
squared-exponential kernel.  The public names are re-exported by
:mod:`nstat.extras.latents.clds`.

References
----------
- Solin A, Särkkä S (2020). *Hilbert space methods for reduced-rank Gaussian
  process regression.* Statistics and Computing 30:419-446.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ive

_VARIANCE_CAPTURED = 0.99


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number; got {value}")


def _as_columns(u: np.ndarray, input_dim: int) -> np.ndarray:
    """Return ``u`` as a finite ``(n, input_dim)`` float array."""
    u = np.asarray(u, dtype=float)
    if u.ndim <= 1:
        u = u.reshape(-1, 1)
    if u.ndim != 2 or u.shape[1] != input_dim:
        raise ValueError(f"u must have shape (n, {input_dim}); got {u.shape}")
    if not np.all(np.isfinite(u)):
        raise ValueError("u must be finite")
    return u


@dataclass(frozen=True)
class ConstantBasis:
    """A single constant feature: the parameter does not depend on ``u``.

    Accepts a covariate with any number of columns and ignores its values.

    Parameters
    ----------
    scale : float
        Prior standard deviation of the constant.
    """

    scale: float = 1.0

    def __post_init__(self) -> None:
        _check_positive(scale=self.scale)

    @property
    def input_dim(self) -> None:
        return None

    @property
    def size(self) -> int:
        return 1

    def __call__(self, u: np.ndarray) -> np.ndarray:
        return np.full((np.asarray(u).shape[0], 1), float(self.scale))


@dataclass(frozen=True)
class PeriodicBasis:
    r"""Fourier features for a periodic covariate such as an angle.

    The kernel is
    :math:`\sigma^2 \exp(-2 \sin^2(\pi \Delta / p) / \kappa^2)`, whose
    Fourier series is known in closed form.

    Parameters
    ----------
    lengthscale : float
        :math:`\kappa`, in radians of phase (whatever the period).
    scale : float
        :math:`\sigma`, the prior standard deviation.
    period : float
        Period of ``u``.  Default ``2 * pi``.
    n_basis : int, optional
        Odd number of features (a constant plus sine/cosine pairs).  By
        default the smallest number that keeps 99% of the prior variance.
    """

    lengthscale: float = 1.0
    scale: float = 1.0
    period: float = 2.0 * np.pi
    n_basis: int | None = None

    def __post_init__(self) -> None:
        _check_positive(
            lengthscale=self.lengthscale, scale=self.scale, period=self.period
        )
        if self.n_basis is not None and (self.n_basis < 1 or self.n_basis % 2 == 0):
            raise ValueError(f"n_basis must be a positive odd integer; got {self.n_basis}")

    @property
    def input_dim(self) -> int:
        return 1

    def _harmonic_variances(self, n_harmonics: int) -> np.ndarray:
        """Fraction of prior variance in harmonics ``0..n_harmonics``."""
        a = self.lengthscale**-2
        variances = 2.0 * ive(np.arange(n_harmonics + 1), a)
        variances[0] *= 0.5
        return variances

    @property
    def size(self) -> int:
        if self.n_basis is not None:
            return int(self.n_basis)
        n_max = int(np.ceil(10.0 / self.lengthscale)) + 10
        captured = np.cumsum(self._harmonic_variances(n_max))
        return 2 * int(np.argmax(captured >= _VARIANCE_CAPTURED)) + 1

    def __call__(self, u: np.ndarray) -> np.ndarray:
        phase = 2.0 * np.pi * _as_columns(u, 1) / self.period
        n_harmonics = (self.size - 1) // 2
        amplitude = self.scale * np.sqrt(self._harmonic_variances(n_harmonics))
        harmonics = phase * np.arange(1, n_harmonics + 1)
        return np.hstack(
            [
                np.full((phase.shape[0], 1), amplitude[0]),
                amplitude[1:] * np.cos(harmonics),
                amplitude[1:] * np.sin(harmonics),
            ]
        )


@dataclass(frozen=True)
class IntervalBasis:
    """Hilbert-space features for a covariate on a bounded interval.

    Approximates a squared-exponential Gaussian process on
    ``[lower, upper]`` with sine functions on a wider interval (Solin &
    Särkkä 2020).  Evaluating outside ``[lower, upper]`` is an error.

    Parameters
    ----------
    lower, upper : float
        Range of ``u``.
    lengthscale : float
        Kernel length-scale, in the units of ``u``.
    scale : float
        Prior standard deviation.
    n_basis : int, optional
        Number of features.  The default keeps about 99% of the prior
        variance.
    """

    lower: float
    upper: float
    lengthscale: float
    scale: float = 1.0
    n_basis: int | None = None

    def __post_init__(self) -> None:
        _check_positive(lengthscale=self.lengthscale, scale=self.scale)
        if not self.upper > self.lower:
            raise ValueError("upper must be greater than lower")
        if self.n_basis is not None and self.n_basis < 1:
            raise ValueError(f"n_basis must be >= 1; got {self.n_basis}")

    @property
    def input_dim(self) -> int:
        return 1

    @property
    def _boundary(self) -> float:
        """Half-width of the wider interval that carries the sine functions.

        The sine functions vanish at its ends, which distorts the kernel at
        ``upper`` by ``exp(-2 * (margin / lengthscale)**2)``: 0.6% here.
        """
        return 0.5 * (self.upper - self.lower) + 1.6 * self.lengthscale

    @property
    def size(self) -> int:
        if self.n_basis is not None:
            return int(self.n_basis)
        # The spectral density is Gaussian; 99% of it lies below 2.6 / lengthscale.
        return int(np.ceil(2.6 * 2.0 * self._boundary / (np.pi * self.lengthscale)))

    def __call__(self, u: np.ndarray) -> np.ndarray:
        u = _as_columns(u, 1)
        slack = 1e-9 * (self.upper - self.lower)
        if np.any(u < self.lower - slack) or np.any(u > self.upper + slack):
            raise ValueError(
                f"u must lie in [{self.lower}, {self.upper}]; "
                f"got values in [{u.min()}, {u.max()}]"
            )
        boundary = self._boundary
        frequency = np.pi * np.arange(1, self.size + 1) / (2.0 * boundary)
        density = (
            self.scale**2
            * np.sqrt(2.0 * np.pi)
            * self.lengthscale
            * np.exp(-0.5 * (self.lengthscale * frequency) ** 2)
        )
        centred = u - 0.5 * (self.lower + self.upper)
        return np.sqrt(density / boundary) * np.sin(frequency * (centred + boundary))


@dataclass(frozen=True)
class ProductBasis:
    """Product of bases, one per column of ``u``.

    The kernel is the product of the component kernels, so parameters vary
    smoothly and jointly with every column.  The number of features is the
    product of the component sizes, and so is the prior standard deviation.
    """

    components: tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        if len(self.components) < 2:
            raise ValueError("ProductBasis needs at least two components")
        if any(basis.input_dim != 1 for basis in self.components):
            raise ValueError("every component of a ProductBasis must take one column")

    @property
    def input_dim(self) -> int:
        return len(self.components)

    @property
    def size(self) -> int:
        return int(np.prod([basis.size for basis in self.components]))

    def __call__(self, u: np.ndarray) -> np.ndarray:
        u = _as_columns(u, self.input_dim)
        features = np.ones((u.shape[0], 1))
        for column, basis in enumerate(self.components):
            factor = basis(u[:, column])
            features = (features[:, :, None] * factor[:, None, :]).reshape(u.shape[0], -1)
        return features
