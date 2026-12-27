# `nstat.extras.latents.clds`

Conditionally linear dynamical systems (CLDS; Geadah et al. 2025) for
population recordings whose dynamics change with something you measured, such
as heading, reach angle, speed or time in the trial. Given that covariate `u`,
the model is linear:

```text
x[t+1] = A(u[t]) x[t] + b(u[t]) + noise with covariance Q
y[t]   = C(u[t]) x[t] + d(u[t]) + noise with covariance R
```

Every entry of `A`, `b`, `C` and `d` varies smoothly with `u` under a
Gaussian-process prior. Python-only extension, no MATLAB nSTAT counterpart.

## Install

```bash
pip install nstat-toolbox
```

Needs only NumPy and SciPy.

## API

| Symbol | Notes |
|---|---|
| `fit_clds(ys, us, *, config, seed=0) -> CLDSResult` | Fit by expectation-maximization. One `(T_k, N)` array and one `(T_k,)` or `(T_k, P)` covariate array per trial; lengths may differ. |
| `CLDSConfig(state_dim, dynamics_basis, emission_basis=None, initial_basis=None, emission_offset=False, observation_noise="diagonal", init="pca", max_iter=200, tol=1e-6, canonicalize=True)` | `None` for a basis keeps that parameter constant. |
| `PeriodicBasis(lengthscale=1.0, scale=1.0, period=2*pi, n_basis=None)` | For angles. The length-scale is in radians of phase. |
| `IntervalBasis(lower, upper, lengthscale, scale=1.0, n_basis=None)` | For bounded covariates, in their own units. |
| `ProductBasis((basis_1, basis_2, ...))` | One basis per covariate column. |
| `ConstantBasis(scale=1.0)` | No dependence on `u`; gives an ordinary linear dynamical system. |
| `CLDSResult` | `dynamics(u)`, `emissions(u)`, `eigenvalues(u)`, `fixed_points(u)`, `smooth(ys, us)`, `log_likelihood(ys, us)`, `co_smooth(ys, us, held_out)`, `log_posterior_trace`, `converged`. |
| `CLDSPosterior` | Returned by `smooth`: `state_means`, `state_covariances`, `log_likelihoods`, one entry per trial. |
| `clds_arrays_from_trials(trials, covariate, *, bin_size_s, transform="sqrt")` | Bins `Trial` objects into `ys` and `us`. |

By default each basis has enough features to keep about 99% of the prior
variance.

## Recipe

```python
import numpy as np
from nstat.extras.latents import (
    CLDSConfig, ConstantBasis, PeriodicBasis, clds_arrays_from_trials, fit_clds,
)

ys, headings = clds_arrays_from_trials(trials, "heading", bin_size_s=0.05)
train, test = slice(0, 40), slice(40, None)

def score(basis):
    fit = fit_clds(ys[train], headings[train], config=CLDSConfig(3, basis))
    return fit.log_likelihood(ys[test], headings[test]), fit

baseline, _ = score(ConstantBasis())
best, fit = max(
    (score(PeriodicBasis(lengthscale=k, scale=s)) for k in (0.5, 1.0, 2.0) for s in (0.3, 1.0)),
    key=lambda result: result[0],
)
grid = np.linspace(0, 2 * np.pi, 100)
speeds = np.abs(fit.eigenvalues(grid))   # how slowly activity decays, by heading
```

Choosing settings and reporting performance on the same held-out trials is
optimistic. Keep a third set for the reported number.

## Worked example

[`examples/extras/latents_clds_demo.py`](../../examples/extras/latents_clds_demo.py)
recovers a simulated head-direction ring and compares it with a constant
linear system at 2, 5, 10 and 20 trials.

## Notes

- **Compare against `ConstantBasis`.** CLDS helps when `u` predicts the latent
  state well. If the constant model does as well on held-out trials, the
  recording gives no evidence that the dynamics depend on `u`.
- **State coordinates are arbitrary.** Eigenvalues, likelihoods and predicted
  observations are comparable between fits. Entries of `A`, `C` and fixed
  points are not, unless you align the coordinates first.
- **One condition per trial.** If `u` never changes within a trial, keep
  `emission_basis=None`. Otherwise each condition can have its own state
  coordinates, and `fit_clds` warns.
- **Fixed points are sensitive.** Where an eigenvalue of `A(u)` is near one,
  small errors in `b(u)` move the fixed point a long way.
- **Observations are treated as Gaussian.** Raw spike counts in short bins are
  not. Use square-root counts in bins wide enough for several spikes, or
  smoothed rates.
- **Priors are in scaled units.** `fit_clds` divides the data by one overall
  scale before fitting and undoes it afterwards, so results do not depend on
  units.
- **Offsets.** `emission_offset=False` follows the paper. Set it to `True`
  when channels have baselines that the latent state should not carry.
- **Run time.** Cost grows with the longest trial, and trials are processed
  together. Split a long recording into segments of a few hundred bins.
- **Local optima.** EM finds a local maximum. `init="prior"` with several
  seeds gives alternative starts.

## Difference from the paper

Equations 19 and 20 of the paper give the bias block of the joint update for
`A` and `b` as `-Phi'Phi`. Setting the derivative of the objective to zero
gives `+Phi'Phi`, which is what this module uses. The module was written from
the paper and shares no code with the authors' implementation.

## Reference

- Geadah V, Nejatbakhsh A, Lipshutz D, Pillow JW, Williams AH (2025).
  *Modeling Neural Activity with Conditionally Linear Dynamical Systems.*
  NeurIPS 2025. [arXiv:2502.18347](https://arxiv.org/abs/2502.18347).
