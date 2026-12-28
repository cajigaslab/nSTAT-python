# AGENT_GUIDE — nSTAT-python for AI assistants

> **Audience:** AI coding assistants (Claude, GPT, Cursor, Copilot, etc.) and
> autonomous agents that need to use the `nstat-python` toolbox correctly.
> Updated: 2026-12-01. Package version: 0.6.1.
>
> The MATLAB reference toolbox lives in a *separate* repository
> (https://github.com/cajigaslab/nSTAT) and is deliberately kept independent
> from this Python port — there is no runtime coupling.  Only the Simulink
> point-process thinning simulator pre-dates this Python port; everything
> else stands alone.

This is a condensed, machine-readable orientation. For human-facing docs,
see [README.md](README.md), [docs/PaperOverview.md](docs/PaperOverview.md),
and [docs/ClassDefinitions.md](docs/ClassDefinitions.md).

---

## 0. MATLAB parity principle — read first, applies everywhere

The single binding contract for this codebase. All other rules in this guide
defer to it.

### 0.1 Exact-mirror rule (binding)

Every function, class, and method that exists in the MATLAB nSTAT toolbox
**must** have an exact mirror in Python. Parity is enforced at **three
levels**, all binding:

**(a) Numerical output** — every MATLAB function/class/method has an exact
Python mirror: same name (MATLAB-style identifiers like `nspikeTrain`,
`GLMFit`, `computeKSStats`, `PPDecodeFilterLinear` are preserved verbatim),
same signature, computing the same scientific quantity. Numerical agreement
within float/RNG tolerance is the default, but Python is allowed (and
encouraged) to:

- Use a more numerically stable algorithm
- Use a more efficient algorithm
- Fix bugs in the MATLAB implementation rather than faithfully reproduce them

These are **not** parity violations — they are the point of porting. Each
such divergence must be documented in `parity/matlab_defects.md` with the
reason. Gold fixtures (`tests/parity/fixtures/matlab_gold/*.mat`) may be
refreshed when justified by an improvement; refresh must be paired with a
defects-ledger entry and a commit body explaining the change.

**(b) Figure content** — same number of figures, same panel layout, same
data shown in each panel, same axis ranges and tick conventions, same
titles / axis labels / legends. If MATLAB shows two representative place
fields and two decoded-path comparisons, Python ships those same four
panels in the same role.

**(c) Figure appearance** — same colormap (e.g., `jet` for MATLAB
heatmaps, not modern viridis substitutions), same line styles (solid
black for "true", dashed blue for "predicted", etc.), same overlay
conventions (Start / Finish markers, trajectory + spike scatter), same
spine / tick treatment. Visual parity is part of the contract; it is not
a stylistic preference.

This is the parity contract. Breaking any of the three levels is a bug.

### 0.2 Extension rule (Python may add, freely)

It is explicitly OK — and encouraged — for Python to ship items that have
**no MATLAB counterpart**:

- New functions, classes, helpers (often under `nstat.extras.*`).
- New notebooks, examples, demos.
- Modern conveniences (lazy imports, type hints, frozen dataclasses, async,
  property accessors, etc.).
- New tooling (gallery generators, parity audit reports, build scripts).

Adding new functionality does **not** violate parity. Parity is about
MATLAB→Python coverage, not Python→MATLAB equivalence.

### 0.3 Organization rule (folder layouts can diverge)

The internal organization of the Python port is free to use Python-native
conventions:

- Folder layouts, package structure, file naming, notebook conventions,
  build tooling, gallery system — all Python-native.
- The MATLAB toolbox uses `+nstat/+decoding/`; Python uses
  `nstat/decoding_algorithms.py`. That difference is fine.
- What matters is the **public function surface**, not the directory tree.

### 0.4 Tests serve parity — they do not constrain it

When a test fails because parity work made Python **more** like MATLAB:

1. **Investigate first.** Read the test source; understand what invariant
   it was protecting and whether that invariant still aligns with parity.
2. **Default action: redesign the test**, not revert the parity work.
   Tests should encode invariants that align with the parity contract, not
   arbitrary constraints from an earlier development state.
3. Reverting parity-improving code to satisfy a stale test is **backwards**.

Concrete examples of legitimate test redesign:

- An audit-delta test (e.g., `figure_delta ≤ 4`) that flags Python adding
  figures to match MATLAB's output: re-baseline the audit YAML; if the
  threshold no longer encodes a real invariant, raise or remove it.
- A "parity notebooks must not download example data" test that fails
  when a parity port legitimately requires the dataset: extend the allowlist
  or reframe the test to permit dataset-dependent notebooks.
- A scope-fence test that flags a registration-dict entry needed for a new
  parity-aligned module: extend the dict, the test isn't catching a regression.

Concrete examples where the test is right and the code is wrong:

- A `matlab_gold/*.mat` fixture that fails after a code change: the gold
  fixture is canonical; the code change broke parity. Revert or fix the code.
- A `test_api_surface.py` row that fails because an `__all__` symbol was
  removed: that's a public-API regression. Restore the symbol.

### 0.5 When in doubt

Default to parity. Ship the MATLAB-mirroring change; redesign the failing
test in the same PR; document the rationale in the commit body so the
record is permanent.

## Re-running the parity check

After any parity-affecting change:
- `make parity-check` — full sweep (~30 min)
- `make parity-check-quick` — composite + SSIM only (~30s)
- `gh workflow run parity-check.yml --ref main` — manual remote dispatch

Documentation:
- `PARITY.md` — user-facing summary
- `parity/matlab_defects.md` — Python improvements over MATLAB (3 entries)
- `parity/matlab_pedagogical_gaps.md` — Python pedagogical extras (5 entries)
- `parity/numerical_drift_spec.yml` — numerical drift entries (10)
- `parity/visual_fidelity.yml` — SSIM gate manifest (23+)

---

## 1. What this package is (one paragraph)

`nstat-python` is a Python port of the MATLAB **nSTAT** (neural spike train
analysis toolbox), tied to Cajigas, Malik & Brown, *J Neurosci Methods*,
211:245-264 (2012). It implements point-process generalized linear models
(GLMs), conditional intensity functions (CIFs), adaptive decoding
(PPAF/PPHF/Kalman/EM), Gaussian-signal analysis (LFP/ECoG/EEG), and the
five canonical paper examples. The Python port preserves MATLAB class
names and method signatures wherever feasible — a deliberate design choice
to keep MATLAB users oriented.

**Install:**

```bash
pip install nstat-toolbox          # PyPI
nstat-install --download-example-data always   # example dataset (figshare, ~150 MB)
```

**Source layout:**

```
nstat/                  104 modules, ~50 kLOC — the package itself (re-derive: find nstat -name '*.py' | xargs wc -l)
examples/paper/         5 canonical paper-example scripts (Cajigas 2012)
examples/tutorials/     6 runnable end-to-end teaching scripts + 1 notebook
examples/extras/        per-bridge demos for nstat.extras
examples/readme_examples/   4 short snippets
notebooks/              Jupyter notebooks (many MATLAB-help-derived; count: ls notebooks/*.ipynb | wc -l)
docs/                   Sphinx + MyST documentation
docs/concepts/          neuroscience + statistics learning track (pages incl. index, glossary, bibliography; ls docs/concepts)
parity/                 MATLAB↔Python parity manifests + audit report
tests/                  pytest suite (re-derive counts: pytest --collect-only -q | tail -1)
tools/{extras_build,notebook_build,paper_examples,parity,release}/  build/maintenance scripts
```

---

## 2. Public API — canonical entry points

`nstat/__init__.py` exposes everything via `__all__`. The following is the
authoritative, current surface (run `python -c "import nstat; print(sorted(nstat.__all__))"`
to re-verify).

### Core data primitives
- `SignalObj` — continuous signal with time axis (LFP/ECoG/EEG); arithmetic, FFT, filtering.
- `Signal` — Python-flavored alias / subclass of `SignalObj` (use either; same class hierarchy).
- `Covariate` — design-matrix column with named labels (subclass of `SignalObj`).
- `nspikeTrain` — a single neuron's spike train. **Note the lowercase 'n'** — preserved from MATLAB.
- `SpikeTrain` — alias for `nspikeTrain`.
- `Events` — discrete event markers.
- `ConfidenceInterval` — CI value/interval with arithmetic.

### Collections
- `nstColl` — collection of `nspikeTrain` objects (ensemble of neurons).
- `SpikeTrainCollection` — alias for `nstColl`.
- `CovColl` — collection of `Covariate` objects.
- `CovariateCollection` — alias for `CovColl`.
- `ConfigColl` — collection of `TrialConfig` objects.
- `ConfigCollection` — alias for `ConfigColl`.

### Experiment / configuration
- `Trial` — bundle of spike trains, covariates, neighbors for one experiment.
- `TrialConfig` — covariate-by-covariate spec (constant / b-spline / unit-impulse).
- `History`, `HistoryBasis` — spike-history kernel design.

### Modeling and inference
- `Analysis` — top-level fit/analysis orchestrator (`GLMFit`, `computeHistLagForAll`, `computeGrangerCausalityMatrix`, etc.).
- `CIF`, `CIFModel` — conditional intensity functions, symbolic ↔ numeric evaluation.
- `LinearCIF` — closed-form (sympy-free) CIF for the two canonical link cases (Poisson log-link, binomial logit-link).  Drop-in compatible with `CIF` for the 5 eval methods used by `DecodingAlgorithms.PPDecode_update`.
- `FitResult` — fit output (coefficients, lambda signal, KS, AIC/BIC).
- `FitResSummary` / `FitSummary` — aggregator across fits/cells.
- `population_time_rescale` → `PopulationTimeRescaleResult` — multivariate
  (marked) point-process time-rescaling GOF (Tao, Weber, Arai & Eden 2018).
  Tests a *population* jointly: a ground-process KS plus a marked χ². Catches
  inter-neuron coupling misfit that the per-neuron `FitResult.computeKSStats`
  misses (e.g. synchronous neurons modeled as independent). Pure NumPy/SciPy,
  operates on per-neuron binned spike counts + model `lambda` per bin.
- `psth` — peri-stimulus time histogram convenience function.

### Decoding
- `DecodingAlgorithms` — class namespace for PPAF / PPHF / Kalman / EM / smoothers (most are static).
- `DecoderSuite` — thin Pythonic wrapper.
- `PoissonGLMResult`, `fit_poisson_glm` — standalone Poisson GLM utility (separate from `Analysis.GLMFit`).

### Simulation
- `simulate_poisson_from_rate(time, rate_hz, rng=None)` — homogeneous/inhomogeneous Poisson simulator.
- `simulate_point_process(...)`, `PointProcessSimulation`.
- `simulate_two_neuron_network(...)`, `NetworkSimulationResult`.
- `run_full_paper_examples(repo_root)` — runs the native paper experiments (eight summaries) programmatically.

### Plot style
- `set_plot_style("modern" | "legacy")` — persists choice in a sidecar file.
- `get_plot_style()` — reads current style.
- `apply_plot_style(fig_or_axes, *, style="")` — applies the (persisted or
  explicitly passed) style to a figure. The paper examples accept
  `--plot-style {modern,legacy}` (default `legacy` for strict paper reproduction).

### Installation / data
- `nstat_install`, `nSTAT_Install` — CLI/programmatic installer.
- `get_dataset_path`, `list_datasets`, `verify_checksums` — dataset registry.
- `ensure_example_data(download=True)` — **importable but not in `__all__`**: `from nstat.data_manager import ensure_example_data`.
- `getPaperDataDirs`, `get_paper_data_dirs` — paths into the example dataset.

### MATLAB bridge (optional)
- `is_matlab_available()`, `get_matlab_nstat_path()`, `set_matlab_nstat_path(path)`.
- `MatlabFallbackWarning` — warning class when a method delegates to MATLAB.

### Exceptions
- `DataNotFoundError`, `MatlabEngineError`, `ParityValidationError`,
  `UnsupportedWorkflowError`.

---

## 3. How to use the toolbox — recipes

### Recipe A: build a Trial from spike times + a covariate

```python
import numpy as np
from nstat import Trial, Covariate, CovariateCollection, nspikeTrain, nstColl

sample_rate = 1000  # Hz

# Spike train for one neuron (spike times in seconds)
spike_times = np.array([0.012, 0.087, 0.123, 0.301])
st = nspikeTrain(spike_times, name="n1", sampleRate=sample_rate,
                 minTime=0.0, maxTime=1.0)

# A continuous covariate (e.g., whisker velocity)
t = np.arange(0, 1.0, 1.0 / sample_rate)
stim = np.sin(2 * np.pi * 5 * t).reshape(-1, 1)
cov = Covariate(t, stim, name="stim", xlabelval="time", xunits="s",
                yunits="mm/s", dataLabels=["stim"])

# A collection of spike trains (single neuron here)
nstc = nstColl([st])
nstc.setMinTime(0.0)
nstc.setMaxTime(1.0)

# A collection of covariates, then assemble the Trial
covc = CovariateCollection([cov])
trial = Trial(nstc, covc)
```

### Recipe B: fit a Poisson GLM with stimulus + history

```python
from nstat import TrialConfig, ConfigCollection, Analysis

cfg = TrialConfig(covMask=[["stim", "stim"]], sampleRate=sample_rate,
                  history=[0.001, 0.002, 0.005, 0.01], name="stim_model")
configs = ConfigCollection([cfg])

# Run the analysis (model selection across configs)
results = Analysis.run_analysis_for_all_neurons(trial, configs)
fit = results[0]   # FitResult for neuron 0 under config 0 (1 config here)
print("AIC:", fit.AIC, "BIC:", fit.BIC)
print("KS stat:", fit.computeKSStats())
# NOTE: this 4-spike toy trial gives degenerate statistics (KS = 1.0); use a
# real recording for meaningful AIC/KS values.
```

For a single GLM fit (no model-selection sweep), use ``Analysis.GLMFit``
directly (``neuronNumber`` is a 0-based index, name, or sequence of either).
It returns a ``GLMFitResult`` dataclass with both named-field and
tuple-unpack access:

```python
from nstat.analysis import Analysis  # GLMFitResult is also exported

result = Analysis.GLMFit(trial, neuronNumber=0, lambdaIndex=1, Algorithm="GLM")
print("AIC:", result.AIC, "BIC:", result.BIC)   # AIC = 2*k + deviance
print("log-lik:", result.loglik)   # per-bin Bernoulli log-likelihood (stats["loglik"])
print("logLL:", result.logLL)      # same value, MATLAB-parity name

# Legacy unpacking still works:
lambda_sig, b, dev, stats, AIC, BIC, logLL, distribution = result
```

### Recipe C: simulate spikes from a rate signal

```python
import numpy as np
from nstat import simulate_poisson_from_rate

t = np.arange(0, 5.0, 0.001)
rate_hz = 20 + 10 * np.cos(2 * np.pi * 1.5 * t)
spikes = simulate_poisson_from_rate(t, rate_hz, rng=np.random.default_rng(0))
```

### Recipe D: load the figshare paper dataset

```python
from nstat.data_manager import ensure_example_data, get_paper_data_dirs

data_root = ensure_example_data(download=True)  # ~150 MB on first call
# OR: data_root = ensure_example_data(download=False)  # raises if missing
mepsc = data_root / "mEPSCs"
place_cells = data_root / "Place Cells"
```

### Recipe E: run a paper example programmatically

```python
from examples.paper.example01_mepsc_poisson import run_example01

run_example01(export_figures=True,
              export_dir=None,        # defaults to docs/figures/example01/
              visible=False,          # headless
              plot_style="modern")    # or "legacy"
```

### Recipe F: regenerate the full figure gallery

```bash
python examples/paper/regenerate_all_figures.py             # legacy style
python examples/paper/regenerate_all_figures.py --plot-style modern
```

### Recipe G: PPAF/PPHF adaptive decoding

```python
import numpy as np
from nstat import DecodingAlgorithms

# Most methods are @staticmethod.  Simulate 2 cells that observe a 1-D
# random-walk state through a log-linear (Poisson) CIF, then decode it.
rng = np.random.default_rng(0)
delta, n_steps = 0.001, 200                      # bin width (s), time bins
A, Q = np.array([[1.0]]), np.array([[1e-3]])     # state transition / noise
x_true = np.cumsum(rng.normal(0.0, 0.03, n_steps))
mu = np.log(20.0 * delta) * np.ones(2)           # per-cell baseline (log rate/bin)
beta = np.array([[1.0, -1.0]])                   # (state_dim, n_cells) tuning
lam = np.exp(mu[:, None] + beta.T @ x_true[None, :])
dN = (rng.random(lam.shape) < lam).astype(float) # (n_cells, n_steps) spikes

# Returns (x_p, W_p, x_u, W_u, x_pT, W_pT, x_uT, W_uT); the *T entries are
# empty unless a target (yT/PiT) is supplied.
x_p, W_p, x_u, W_u, *_ = DecodingAlgorithms.PPDecodeFilterLinear(
    A, Q, dN, mu, beta, "poisson", delta)
print(x_u.shape)   # (1, n_steps) -- posterior mean state estimates
```

### Recipe H: 2-D place-cell encoding + PPAF decoding

For the canonical example08 pipeline (B-spline Poisson encoder per
cell → quadratic-CIF refit → PPDecodeFilterLinear) wrapped behind one
call, use `nstat.extras.decoding.fit_place_field_decoder`:

First, a small synthetic ``trial`` and ``position`` so the recipe runs
end to end (with real data, ``trial`` is your ``nstat.Trial`` and
``position`` is ``(n_time, 2)``, aligned to the trial covariate sample grid,
i.e. ``trial.covarColl.getCov(0).data``):

```python
import numpy as np
from nstat import Trial, Covariate, CovariateCollection, nspikeTrain, nstColl

# Synthetic stand-in data: a smooth 2-D trajectory in the unit box and three
# Gaussian place cells (replace with your own Trial / position array).
rng = np.random.default_rng(0)
duration, fs = 60.0, 50.0
t = np.arange(int(duration * fs)) / fs
pos0 = 0.5 + 0.35 * np.column_stack([np.sin(2 * np.pi * t / 17.0),
                                     np.cos(2 * np.pi * t / 23.0)])
trains = []
for cx, cy in [(0.25, 0.25), (0.75, 0.75), (0.5, 0.5)]:
    rate = 20.0 * np.exp(-((pos0[:, 0] - cx) ** 2 + (pos0[:, 1] - cy) ** 2) / (2 * 0.15 ** 2))
    spk = t[rng.random(t.size) < rate / fs]
    trains.append(nspikeTrain(spk, minTime=0.0, maxTime=duration))
covs = CovariateCollection([
    Covariate(t, pos0[:, 0], "x_pos", "time", "s", "m", ["x"]),
    Covariate(t, pos0[:, 1], "y_pos", "time", "s", "m", ["y"]),
])
trial = Trial(nstColl(trains), covs)
position = np.column_stack([trial.covarColl.getCov(0).data.reshape(-1),
                            trial.covarColl.getCov(1).data.reshape(-1)])
```

```python
from nstat.extras.decoding import (
    PlaceFieldDecoderConfig, fit_place_field_decoder,
)

# On a short synthetic trial like the one above, decode_filter="nonlinear"
# is more stable; "linear" suits long, smooth trajectories (example08).
cfg = PlaceFieldDecoderConfig(
    bin_width_s=0.020,
    n_basis_per_dim=8,
    cif_kind="quadratic",       # or "linear"
    decode_filter="linear",     # PR #198 O(C*T) fast path; "nonlinear" for full CIF
    min_n_spikes_per_cell=10,
)
result = fit_place_field_decoder(trial, position, config=cfg)
print(result.decoded_position.shape, result.mean_decoding_error)
print("kept:", result.cell_indices_kept, "skipped:", result.cell_indices_skipped)
```

Pure-core wrapper (no opt-deps).  See
[docs/extras/decoding_place_field.md](docs/extras/decoding_place_field.md)
for the full API table and
[examples/extras/decoding_place_field_demo.py](examples/extras/decoding_place_field_demo.py)
for a runnable demo -- an ~80-unit, non-uniformly-tuned M1 population
built on `fit_poisson_glm` that contrasts a population-vector decode
against a maximum-likelihood decode of reach direction, reproducing
Sanger (1996)'s population-vector-bias result.  The unwrapped reference
workflow with held-out spatial GoF lives in
[examples/paper/example08_real_place_cells.py](examples/paper/example08_real_place_cells.py).

---

## 4. Toolbox capabilities — what nSTAT does well

- **Point-process GLM fitting** for spike trains with stimulus + history,
  including model-order selection via AIC/BIC and KS-based goodness-of-fit
  (time-rescaling theorem).
- **Conditional intensity functions** as symbolic objects (`sympy`-backed)
  with batch evaluation and exact-form CIF arithmetic.
- **State-space decoding**: linear/nonlinear point-process adaptive filters
  (PPAF), hybrid filters (PPHF mixing discrete + continuous state), Kalman
  filter/smoother for Gaussian observations.
- **Basis families**: b-spline / unit-impulse / Gaussian / Zernike
  polynomial bases for receptive-field modeling.
- **Ensemble analyses**: Granger causality matrix on neuron pairs,
  history-coefficient summaries across populations.
- **Simulation**: thinning-based Poisson, two-neuron network with
  reciprocal coupling, parametric CIF simulation.
- **MATLAB interop**: optional bridge via `matlab.engine` for direct
  numerical comparison (`is_matlab_available()`); the package gracefully
  degrades to pure-Python when MATLAB is absent.
- **Parity tracking**: every public class is audited against the MATLAB
  reference (see [parity/report.md](parity/report.md)).

---

## 5. Limitations — what NOT to assume

### 5.1 API gaps vs the MATLAB reference

These MATLAB methods exist but are **not yet ported** to Python (tracked in
[AUDIT_REPORT.md](AUDIT_REPORT.md) §3, which predates the EM ports: the
`KF_EM`, `PP_EM`, `PPLFP_EM` and `mPPCO_*` state-space EM families **are**
ported in core `DecodingAlgorithms` -- see §5.7):

- `DecodingAlgorithms.PP_EM`'s Ikeda acceleration step (`EnableIkeda = 1`
  raises `NotImplementedError`).
- `DecodingAlgorithms.computeSpikeRateCIs`, `computeSpikeRateDiffCIs` (Monte Carlo CIs).
- `FitResSummary.plotCoeffsWithoutHistory`, `plotHistCoeffs`.
- `Trial.toStructure` / `fromStructure` (serialization round-trip),
  `Trial.getNumHist`, `Trial.findMinSampleRate`.
- Various `SignalObj` plotting/variability methods (`plotVariability`,
  `plotAllVariability`, `alignToMax`, `windowedSignal`, etc.).

> **Python-only state-space EM alternatives in `nstat.extras`.** Besides the
> core MATLAB mirrors (`DecodingAlgorithms.KF_EM` / `PP_EM` / `PPLFP_EM`,
> §5.7), independent Python implementations ship in the opt-in
> [`nstat.extras.em.dynamax_bridge`](docs/extras/em_dynamax.md)
> module: `fit_linear_gaussian_em` (KF_EM), `fit_point_process_em` (PP_EM),
> `fit_hybrid_em` (mPPCO_EM), plus `cmgf_poisson_filter` /
> `cmgf_poisson_smoother` for point-process inference on a known model.
> To check fit quality, use `point_process_predictive_ll` /
> `hybrid_predictive_ll` — a true held-out predictive log-likelihood
> (pure NumPy, no dynamax needed), **not** the trainers' surrogate
> `marginal_log_likelihoods` trace.
> Install with `pip install nstat-toolbox[dynamax]`. These are
> independent reimplementations (Smith & Brown 2003 PPLDS algorithm +
> Dynamax primitives), not bit-exact MATLAB ports — see the help file
> for the parity and weak-observability caveats.

**If an agent needs one of these, raise the gap explicitly — do not silently
substitute a related Python method.**

### 5.2 Behavioral differences vs MATLAB

Documented in [AUDIT_REPORT.md](AUDIT_REPORT.md) §4. The substantive ones:

| Class | Difference |
|---|---|
| `Analysis` | `GLMFit` fits the poisson `'GLM'` by Newton-Raphson with no ridge by default (`l2=0.0`; the standalone `nstat.glm.fit_poisson_glm` defaults to `l2=1e-6`), where MATLAB's `glmfit` uses IRLS: the same MLE, agreeing to solver tolerance, not bit for bit. A rank-deficient design is handled as `glmfit` does (dependent columns get coefficient 0, SE 0). The binomial `'BNLRCG'` fit runs to the MLE, where MATLAB's truncated conjugate-gradient `bnlrCG` stops short (about 1e-4 apart on the EM GLM M-step gold). |
| `DecodingAlgorithms.kalman_fixedIntervalSmoother` | Python uses smoother-index extraction (approximation); MATLAB uses exact state augmentation. Differs at intermediate lags. |
| `DecodingAlgorithms.ComputeStimulusCIs` | Python public path uses Gaussian approximation; MATLAB uses Monte Carlo. For Monte Carlo, call `_ComputeStimulusCIs_MC` explicitly. |
| `DecodingAlgorithms.PPHybridFilter` | Evaluates the CIF objects directly, so nonlinear CIF models work, with or without a reach target (`yT`, `PiT`). Estimating the target (`estimateTarget=1`) is not supported and raises `NotImplementedError`. |
| `SignalObj` arithmetic | Python does NOT auto-align time grids via `makeCompatible`; raises `ValueError` if grids differ. Users must `resample()` manually. |
| `nspikeTrain` burst stats | Burst statistics go stale after `setMinTime`/`setMaxTime` in Python (cache invalidation gap). |
| `SpikeTrainCollection.psthBars` | Uses a deterministic smoothing fallback, not the MATLAB BARS package. |

### 5.3 Known Python-side bugs / footguns

Most of the audit-reported bugs have been **fixed** in this branch; the
list below records the current state.

**Fixed:**

- ✅ `SpikeTrainCollection.toSpikeTrain` maxTime now sums per-train
  durations (was: `maxTime * len(selector)`).  Homogeneous-collection
  behavior unchanged.
- ✅ `SpikeTrainCollection.getNST` now copies-then-resamples (non-destructive).
- ✅ `SpikeTrainCollection.addSingleSpikeToColl` now amortized O(1) per add
  (was: O(n²) — resampled all existing trains on every append).
- ✅ `Analysis.run_analysis_for_neuron` exception handling tightened:
  KS / validation-lambda failures now emit a `RuntimeWarning` instead of
  silently swallowing all `Exception` subclasses.
- ✅ `Analysis.GLMFit` now returns a **`GLMFitResult` dataclass** with
  named fields *and* tuple-unpacking back-compat
  (`lambda_signal, b, dev, stats, AIC, BIC, logLL, distribution = GLMFit(...)`
  still works).  A true Bernoulli/Poisson log-likelihood is exposed at
  `result.loglik` (and `stats["loglik"]`).  `result.logLL` and
  `stats["matlab_logLL"]` carry the same per-bin Bernoulli value under the
  MATLAB-parity names.  (`AIC`/`BIC` are `2k + deviance` / `k*ln(n) + deviance`.)
- ✅ `FitResult` lambda aliases: the 9 historical aliases
  (`lambda_obj`, `lambda_model`, `lambda_result`, `lambdaObj`,
  `lambdaCov`, `lambda_sig`, `lambda_data`, `lambda_values`, `lambda_time`,
  `lambda_rate`) now emit `DeprecationWarning`.  Use `lambda_signal`
  (canonical) or `lambdaSignal` (MATLAB-style alias, no warning).
- ✅ `matplotlib.use("Agg")` is **no longer** called at import time;
  user-chosen backends survive `import nstat`.
- ✅ The three previously broken examples (`basic_data_workflow.py`,
  `fit_poisson_glm.py`, `simulate_population_psth.py`) now work —
  `simulate_cif_from_stimulus` is implemented in `nstat.simulation`.
- ✅ `ensure_example_data` now respects `NSTAT_OFFLINE=1` and emits a
  helpful error pointing at `nstat-install --download-example-data always`.

**Verified false alarms (no bug):**

- `SignalObj.setMaxTime` off-by-one: verified inclusive of the boundary
  sample, symmetric with `setMinTime`.
- `History.toFilter` `start_sample + 1`: verified as the intentional
  leading-zero filter-coefficient offset.
- `nspikeTrain.computeStatistics` "double +1" on `avgSpikesPerBurst`:
  this is the MATLAB convention (gold fixture confirms `avg = mean(counts) + 1`).
  Documented inline.

**Still present:**

- **`np.random.rand` (legacy API)** is used in `nstat.trial:1865`;
  reproducibility via `np.random.default_rng(seed)` is not yet plumbed.

### 5.4 Module layout (post-refactor)

Line counts below are approximate (re-derive: `wc -l nstat/core.py nstat/trial.py`).

- `nstat/core.py` (~2,300 lines) hosts `SignalObj` + `Covariate`.  The
  `nspikeTrain` class was extracted to `nstat/_spike_train_impl.py`
  (private module).  `from nstat.core import nspikeTrain` and
  `from nstat.nspikeTrain import nspikeTrain` continue to work.
- `nstat/trial.py` (~3,150 lines) hosts `CovariateCollection`,
  `SpikeTrainCollection`, and `Trial`.  `TrialConfig`/`ConfigCollection`
  were extracted to `nstat/_trial_config_impl.py`.  All legacy import
  paths continue to work.
- `Analysis.GLMFit` now returns `GLMFitResult` (a dataclass with `__iter__`)
  — see Recipe B.

### 5.5 Architectural / structural notes

- **MATLAB-style import shims** exist (e.g., `from nstat.SignalObj import
  SignalObj`); both shim paths and canonical paths work. Prefer canonical
  paths from `nstat/__init__.py` for new code.
- **`core.py` (~2,300 lines) and `trial.py` (~3,150 lines)** still
  host several classes each, but the largest single classes (`nspikeTrain`,
  `TrialConfig`/`ConfigCollection`) were extracted to private impl modules
  in v0.3.1 — see §5.4 above.  No further splits are currently
  planned; do not rely on internal file layout.
- **Two parallel install entry points** exist: `nstat.install.main` and
  `nstat.nstat_install.nSTAT_Install`. Prefer the `nstat-install` CLI.
- **Data sourcing**: paper-example data is on figshare (DOI
  10.6084/m9.figshare.4834640.v3, ~150 MB). It is **not** in the git repo.
  `ensure_example_data(download=True)` fetches it; `download=False` raises
  if absent. Set `NSTAT_OFFLINE=1` (or pass `download=False`) in offline
  contexts and handle the resulting `FileNotFoundError`; point
  `NSTAT_DATA_DIR` at an existing local copy to skip the download.

### 5.6 What the package is NOT (and where to look instead)

For each scope gap, the recommended ecosystem peer is named.  Many are
wired up via opt-in bridges under `nstat.extras` — see the "Related
Python projects" table in `README.md` for install commands.

- **Not** a real-time decoding pipeline.  Decoding methods are
  offline/batch.
- **Not** a deep-learning toolkit. There are no neural-network models;
  fits are GLM/state-space classical statistics.  A bridge to PyTorch
  decoders is a possible future `nstat.extras` addition; none exists today.
- **Not** a spike-sorting toolkit.  Spike times are assumed to be
  pre-sorted.  Use [SpikeInterface](https://github.com/SpikeInterface/spikeinterface)
  upstream; pipe its output through `nstat.extras.interop.neo`.
- **Not** an LFP/EEG signal-processing library on its own.  `SignalObj`
  has periodogram / spectrogram methods, but for serious spectral
  analysis use [nitime](https://github.com/nipy/nitime) (multitaper),
  [MNE](https://mne.tools) (time-frequency), or
  [ssqueezepy](https://github.com/OverLordGoldDragon/ssqueezepy)
  (synchrosqueeze).  A [mne-connectivity](https://github.com/mne-tools/mne-connectivity)
  bridge is preferable over `spectral_connectivity` due to GPL-3
  incompatibility (`parity/integration_opportunities.md` documents
  the license analysis).
- **Not** an NWB / Neo / pynapple reader.  Use the opt-in bridges:
  `nstat.extras.interop.nwb`, `.neo`, `.pynapple`.
- **Not** a spike-train distance-metric library.  Use the opt-in
  `nstat.extras.metrics.spike_distances` wrapper around PySpike
  (ISI / SPIKE / SPIKE-synchronization).
- **Not** a general state-space EM toolbox.  The MATLAB nSTAT `KF_EM`,
  `PP_EM` and `PPLFP_EM` (`mPPCO_*`) families are ported as MATLAB mirrors
  (§5.7); for other state-space models use
  [Dynamax](https://github.com/probml/dynamax) (opt-in bridge
  `nstat.extras.em.dynamax_bridge`).
- **Not** a spatial / spatiotemporal point-process estimator in core.
  The Python-only `nstat.extras.spatial` module adds LGCP rate maps
  (Laplace), inhomogeneous second-order goodness-of-fit, and the
  discrete-time-rescaling KS correction (pure NumPy/SciPy core; optional
  `tick` / `DPPy` / `gpflow` bridges via `[hawkes]` / `[dpp]` /
  `[spatial-gp]`).  Tensor-product B-spline log-rate bases
  (`bspline_basis_1d`, `bspline_basis_2d`, `BSplineBasis2D`; de Boor 1978,
  Eilers-Marx 1996) produce a design matrix that drops straight into
  `nstat.glm.fit_poisson_glm` as the `x` argument, and the P-spline
  second-difference penalty is available via `BSplineBasis2D.gram()`.
  The basis-projected `lgcp_fit_glm(points, domain, basis, prior)`
  (Diggle-Moraga-Rowlingson-Taylor 2013; Wood 2017 *GAMs*) fits an LGCP
  through penalized Poisson IRLS on the B-spline coefficients — pair it
  with `MaternPrior(nu, length_scale, marginal_var)` (the GP prior
  evaluated at the basis' Greville abscissae) and prefer it over the
  dense per-cell `lgcp_fit` when the grid is large (`G >= 50`), since
  the cubic cost scales with the basis dimension `K` rather than the
  cell count `G*G`.
  The `pair_correlation` / `k_inhom` / `l_function` estimators take an
  `edge_correction` keyword (default `"epanechnikov"`; also `"isotropic"`
  for Ripley 1976/1977, `"translation"` for Ohser 1983, `"border"` for
  Baddeley-Rubak-Turner 2015).  The same module also exposes pure-NumPy
  spatiotemporal-wave diagnostics — `bartlett_spectrum` (the frequency
  × wave-vector spectrum of a Hawkes triggering matrix),
  `reconstruct_kernel` (the parametric exponential-kernel
  reconstruction), and `detect_wave_peaks` returning a
  `WaveAnalysisResult` with `(freq, kx, ky, power, speed, direction)`
  for each accepted peak.  No MATLAB counterpart, so no
  `parity/manifest.yml` entry.  See
  [`docs/extras/spatial_point_processes.md`](docs/extras/spatial_point_processes.md).
  The per-channel discrete-time test `multivariate_time_rescaling` and
  the population coupling test `nstat.population_time_rescale` (Tao
  et al. 2018) compose via `multivariate_gof_with_coupling`, which
  runs both on the same data and returns a `CoupledMarkedGOFResult`.
  The second-order GoF suite extends to multi-type and marked patterns:
  `cross_k_inhom` / `cross_pair_correlation` (Baddeley-Møller-Waagepetersen
  2000) test the bivariate Poisson null between two disjoint label
  classes; `mark_correlation` (Schlather 2001 product kernel, Stoyan-
  Stoyan 1994 §13) and `mark_variogram` (Cressie-Hawkins 1980) probe
  mark / geometry independence on a single labelled pattern.  `global_envelope`
  now forwards an `edge_correction` keyword to its per-curve summary
  statistic so the Monte-Carlo envelope can be built under any of the
  four published corrections.  `rescaled_acf` returns a `RescaledACFResult`
  (lag autocorrelation of the rescaled-time variates with a Bartlett
  band; Brown et al. 2002, Andersen 1997, Truccolo et al. 2005) — the
  serial-dependence diagnostic the marginal KS test is blind to.
  `pp_residuals_smoothed` returns kernel-smoothed Pearson residuals on
  a uniform time grid for time-localised mis-fit detection.
  `bartlett_density_from_pcf` returns the Hankel-zero transform of
  `(g(r) − 1)` — the 2-D spatial Bartlett spectral density (Bartlett
  1964; Møller-Syversveen-Waagepetersen 1998; Stein 1999 §3), accurate
  over the body of the wavenumber grid and useful for comparing an
  empirical pair correlation to an LGCP closed form.
  Three **cluster Cox process** simulators and their closed-form pair
  correlations live in `nstat.extras.spatial.cluster_cox`: the Thomas
  process (Thomas 1949) with Gaussian offspring displacement
  `simulate_thomas` / `thomas_pair_correlation` (parameters carried by
  `ThomasProcess(intensity_parent, mu_offspring, sigma)`), the Matérn
  cluster process (Matérn 1986) with uniform-on-disc offspring
  `simulate_matern_cluster` / `matern_cluster_pair_correlation`
  (`MaternClusterProcess(intensity_parent, mu_offspring, radius)`),
  and the generic Neyman-Scott Cox (Neyman & Scott 1958)
  `simulate_neyman_scott` taking a user-supplied displacement kernel
  via `NeymanScottCox(..., offspring_kernel=..., pad=...)`.  All three simulators take a
  `window=(xmin, ymin, xmax, ymax)` 4-tuple and an `rng=
  np.random.default_rng(seed)`.  The companion minimum-contrast
  estimator (Diggle 2013 §6.2.1; Møller-Waagepetersen 2003 §4.2) lives
  in `nstat.extras.spatial.inference`: `min_contrast_estimator(g_emp,
  g_model_fn, r_grid, theta0, *, bounds=None, q=0.25)` returns a
  `MinContrastResult(theta_hat, objective_value, g_model_at_theta,
  n_iter, success, message)`; `fit_thomas(points, domain, r_grid)` and
  `fit_matern_cluster(points, domain, r_grid)` are the
  parametric-shape convenience wrappers (they estimate `(sigma,
  intensity_parent)` or `(radius, intensity_parent)`; `mu_offspring`
  does not enter the pair correlation, so derive it post-hoc as
  `n / (lambda_p_hat * |W|)`).
  Three **Gibbs interaction models** live in
  `nstat.extras.spatial.gibbs` — the *repulsive / inhibitory*
  counterpart to the cluster Cox catalogue.  Frozen dataclasses
  `GibbsStrauss(beta, gamma, R)` (Strauss 1975), `HardcoreProcess(beta,
  R)` (Strauss limit `gamma -> 0`), and `AreaInteractionProcess(beta,
  eta, R)` (Widom-Rowlinson 1970; Baddeley-van Lieshout 1995) carry the
  parameters; `simulate_strauss_birth_death(process, window, *,
  n_steps=5000, pixel_resolution=256, rng)` runs a Metropolis-Hastings
  birth-death chain (Geyer 1999) for both Strauss and area-interaction
  (dispatched on the dataclass type) with a 50% burn-in, and
  `simulate_hardcore_rejection(process, window, *, rng, max_attempts=
  10000)` does dart-throwing for the hard-core process (raising with the
  documented birth-death fallback hint if acceptance drops below
  10%).  `pseudo_likelihood_fit(points, model_type, window, *, R,
  n_dummy_per_event=10, l2=1e-6, pixel_resolution=256, rng=None)` fits
  any of the three by the Berman-Turner (1992) reformulation of the
  Besag (1977) pseudo-likelihood as a Poisson GLM — solved by
  composition with `nstat.glm.fit_poisson_glm` (it is the only
  `nstat.glm` consumer in the spatial extras).  Returns a
  `GibbsFitResult(model_type, params, R, pseudo_log_likelihood, n_data,
  n_dummy, glm_result)`; the PLL is recomputed from
  `glm_result.coefficients`, NOT read off the GLM's optimizer state.
  Strauss fits emit `UserWarning("data appears clustered; consider
  fit_thomas")` when the raw `gamma` exceeds 1, and `gamma` is clipped
  to 1 in the returned `params`.
  Single-realisation **univariate Hawkes EM** lives in
  `nstat.extras.spatial.hawkes_em` — pure NumPy, no `[hawkes]` dep.  The
  Veen-Schoenberg (2008) branching-structure EM with closed-form
  M-step recovers `(mu, alpha, beta)` of a Hawkes(mu, alpha*exp(-beta t))
  process from spike times: `HawkesEMSpec(mu0=None, alpha0=0.5,
  beta0=1.0, max_iter=100, tol=1e-6)` carries the configuration
  (auto-inferring `mu0 = N/T` when `None`, and warning when
  `alpha0/beta0 >= 1` is super-critical); `em_hawkes_exponential(
  event_times, T, *, spec=None, return_responsibilities=False)` runs the
  fit and returns `HawkesEMResult(mu_hat, alpha_hat, beta_hat,
  log_likelihood_trace, n_iter, converged, responsibilities)` with a
  `.branching_ratio` property (`alpha_hat/beta_hat`).  The optional CSR
  `responsibilities` matrix is lower-triangular: row `i` is event `i`'s
  parent distribution (cell `[i, i]` = spontaneous-of-`i` probability,
  cell `[i, j]` with `j < i` = probability `j` triggered `i`); rows sum
  to 1.  The companion Ogata-thinning simulator
  `simulate_hawkes_exponential(mu, alpha, beta, T, *, rng)` returns
  sorted event times and rejects super-critical configurations.  Memory
  is `O(N^2)` (the dense time-difference matrix) — for `N >> 5000`
  prefer the optional tick-backed multivariate
  `hawkes_bridge.fit_hawkes_exp`.  Single-realisation Hawkes is weakly
  identified between `alpha` and `beta`; the branching ratio is the
  tight summary, individual parameters are noisier.  Marsan & Lengliné
  (2008) extended the same EM to cascaded space-time triggering in
  seismology — the same mathematical machinery as the neural-spiking
  analogue.
  The **SBM-prior multivariate generalisation** lives in
  `nstat.extras.spatial.sbm_hawkes` (Linderman & Adams 2014):
  `N` processes are pooled into `K` latent communities with a `K x K`
  block-coupling matrix.  `SBMHawkesSpec(n_blocks, alpha0=0.3,
  alpha0_off=0.05, beta0=1.0, max_iter=100, tol=1e-6,
  z_init="kmeans-rate")` configures the EM; `em_sbm_hawkes(
  event_times_per_process, T, *, spec, seed=None)` runs hard-EM with a
  closed-form `(mu, beta, A)` M-step and a greedy accept-if-LL-up
  update for `z`, returning `SBMHawkesResult(z_hat, A_hat, beta_hat,
  mu_hat, log_likelihood_trace, n_iter, converged, n_processes,
  n_blocks)`.  Block labels are arbitrary — recovery must be compared
  up to permutation (Hungarian alignment via
  `scipy.optimize.linear_sum_assignment`).  The companion simulator
  `simulate_sbm_hawkes(z, A, beta, mu, T, *, rng)` rejects
  configurations where the *pairwise* spectral radius of `A * diag(
  K_counts) / beta` reaches 1.  Recommended `N <= ~30` and total
  events `<= ~5000` because the implementation builds an `O(sum_n n_n *
  N)` per-receiver kernel-response cache for each beta value.
  End-to-end demos: `examples/paper/example06_place_fields_glm_basis.py`,
  `examples/paper/example07_spatiotemporal_hawkes_waves.py`,
  `examples/paper/example08_real_place_cells.py`; companion
  notebooks `notebooks/PlaceFieldGLMBasis.ipynb`,
  `notebooks/HawkesWaveAnalysis.ipynb`,
  `notebooks/RealPlaceCellDecoding.ipynb`,
  `notebooks/MultitypeCrossK.ipynb`.
  A **spatiotemporal tier** (v0.6.0, all pure NumPy/SciPy, no MATLAB
  counterpart) extends the whole catalogue above from static spatial
  `(x, y)` patterns to full space-time `(x, y, t)` patterns, in six
  new modules: **ST intensity** —
  `intensity_st_kde(points, times, *, domain, period=None, bw_space=None,
  bw_time=None, separable=False, grid=(40,40,40), kernel="gaussian")`
  (Diggle 2013 Ch. 7 boundary-corrected product-kernel `lambda_hat(x,t)`)
  returns `STIntensityResult` with `.evaluate(x, t)`. **ST second-order
  GoF** — `k_st_inhom` / `pair_correlation_st` / `global_envelope_st`
  (Diggle-Chetwynd-Haggkvist-Morris 1995; Gabriel-Diggle 2009;
  Møller-Ghorbani 2012; Myllymäki et al. 2017) are the space-time
  analogues of `k_inhom`/`pair_correlation`/`global_envelope` above,
  returning `STKResult`/`STEnvelopeResult`; the space-time Poisson null
  is `K_st(r,t) = pi*r**2*2*t`, `g(r,t) = 1`. **Spatial Hawkes/ETAS** —
  `em_spatial_hawkes(points, times, *, domain, T, spec=None,
  return_responsibilities=False)` (Veen-Schoenberg 2008 branching EM
  with a homogeneous background and an isotropic-Gaussian-in-space x
  exponential-in-time triggering kernel) returns `SpatialHawkesResult`;
  because both kernel factors are individually normalised, `K_branch_hat`
  *is* the branching ratio directly (unlike the static `hawkes_em`'s
  `alpha/beta` ratio); `SpatialHawkesSpec` carries the initial guesses,
  and `simulate_spatial_hawkes(mu, K_branch, c, sigma_space, *, domain,
  T, rng)` is the companion branching simulator. **ST-LGCP** —
  `lgcp_st_fit(points, times, *, domain, period, grid=(24,24,24),
  length_scale_space=0.12, length_scale_time=0.1, nu=1.5, variance=1.0,
  ...)` fits a separable Matern-GP-prior log-rate field on a 3-D
  `(x, y, t)` grid by a Kronecker-structured, matrix-free
  conjugate-gradient Laplace approximation (Rasmussen-Williams 2006;
  Saatci 2011) — `variance -> inf` is the Poisson-MLE limit, not
  `variance -> 0` — returning `LGCPSTResult` with `.rate_map(t,
  level=0.90)` (a log-normal credible band at a queried time slice) and
  `.intensity_fn()`. **Cox-Hawkes** — `fit_cox_hawkes(points, times, *,
  domain, period, grid=(24,24,24), ...)` composes an LGCP background
  with spatial-Hawkes excitation (Miscouridou et al. 2022) via an
  alternating declustering EM with a deterministic weighted-histogram
  background M-step (no RNG parameter; bit-identical repeat calls),
  returning `CoxHawkesResult` (`background`, `K_branch_hat`, `c_hat`,
  `sigma_space_hat`, `background_fraction`); its `length_scale_space`/
  `length_scale_time` defaults assume a unit-square domain, so rescale
  them (or fit on a normalised domain) for a physically-sized array.
  `simulate_cox_hawkes(background_intensity_fn, K_branch, c, sigma_space,
  *, domain, T, rng, bg_max=None)` is the matching two-stage (LGCP
  -background immigrants + Hawkes cascade) simulator. **Modulated
  renewal** — `fit_modulated_renewal(spike_times, covariates, *,
  renewal="inverse_gaussian", basis=None, dt=None, penalty=0.0,
  max_iter=100, tol=1e-6, n_inner=12)` (Barbieri-Quirk-Frank-Wilson-Brown
  2001; Cox 1955) fits a rate-modulated conditional-ISI CIF
  `lambda(t|H_t) = lambda_0(t) * r(s(t); theta)` by alternating a
  Poisson-GLM beta-step (damped-Picard inner loop) with a 1-D renewal
  -shape theta-step, returning `ModulatedRenewalResult` (`.rate_fn()`,
  `.cv = 1/sqrt(shape_param)`); `simulate_modulated_renewal(
  rate_fn_or_beta, shape_param, *, T, renewal="inverse_gaussian", rng,
  dt=0.001)` is the time-rescaling-inverse simulator, and
  `renewal_hazard(tau, shape_param, renewal=...)` /
  `renewal_cdf(u, shape_param, renewal=...)` expose the gamma / inverse
  -Gaussian renewal hazard and CDF (the latter is the PIT used for the
  time-rescaling GoF tie).  Demos:
  `examples/extras/spatial_stlgcp_microelectrode_demo.py`,
  `examples/extras/spatial_gof_ecog_demo.py`,
  `examples/extras/spatial_hawkes_ecog_demo.py`,
  `examples/extras/modulated_renewal_microelectrode_demo.py`.
- **Not** distributed.  All routines are single-process NumPy / SciPy.

### Latents — Gaussian-Process Factor Analysis (`nstat.extras.latents`)

- **Subpackage scope.**  `nstat.extras.latents` ships latent-dynamics /
  dimensionality-reduction bridges.  Pure Python-only extensions; no
  MATLAB nSTAT counterpart.  Install via
  `pip install nstat-toolbox[latents]` (pulls Elephant + Neo +
  quantities, ~50 MB).
- **GPFA bridge.**  `nstat.extras.latents.gpfa_bridge` wraps
  `elephant.gpfa.GPFA` (Yu et al. 2009, *J. Neurophysiol.* 102(1)) —
  smooth low-dimensional latent trajectories from simultaneous multi-
  trial spike trains.  Three public symbols (re-exported at
  `nstat.extras.latents`):
  - `GPFAConfig(x_dim, bin_size_s=0.02, em_max_iter=500, em_tol=1e-8,
    min_var_frac=0.01)` — frozen dataclass with `__post_init__`
    validation.
  - `fit_gpfa(spike_trains, *, config=None, seed=None) -> GPFAResult` —
    main entry point.  Accepts `list[Trial]` (native nstat) or
    `list[list[neo.SpikeTrain]]` (Elephant native shape); requires
    `>=2` trials (covariance estimation is degenerate on a single
    trial).
  - `GPFAResult(latent_trajectories, x_dim, bin_size_s, n_trials,
    log_likelihood, elephant_model)` — per-trial latents stored as
    `(n_bins, x_dim)` (nstat `(time, feature)` convention; Elephant's
    native `(x_dim, n_bins)` is transposed inside the bridge).
    `elephant_model` is the fitted `elephant.gpfa.GPFA` instance,
    exposed so callers can re-`transform()` held-out data without
    re-wrapping.
- **Seed semantics.**  Elephant's GPFA consumes the legacy module-level
  numpy RNG (no `rng=` parameter).  `seed=` on `fit_gpfa` wraps the fit
  in `np.random.get_state()` / `set_state()` so it's reproducible AND
  the caller's RNG context is preserved on exit — the sole exception
  to the `default_rng`-only convention.
- **Demo.**  `examples/extras/latents_gpfa_demo.py` runs a 12-trial
  (6 reach conditions x 2 trials each) synthetic recovery of a
  single-trial rotational M1/PMd manifold from a shared 2-D
  skew-symmetric rotation generator; details and gotchas in
  [`docs/extras/latents_gpfa.md`](docs/extras/latents_gpfa.md).

### Latents — conditionally linear dynamical systems (`nstat.extras.latents.clds`)

- **Model.**  `x[t+1] = A(u[t]) x[t] + b(u[t]) + noise`,
  `y[t] = C(u[t]) x[t] + d(u[t]) + noise`, with Gaussian-process priors over
  the covariate `u` on every parameter (Geadah et al. 2025,
  arXiv:2502.18347).  Pure NumPy/SciPy; no MATLAB counterpart.
- **Entry points.**  `fit_clds(ys, us, *, config, seed=0) -> CLDSResult`
  takes one `(T_k, N)` array and one covariate array per trial.
  `clds_arrays_from_trials(trials, covariate, *, bin_size_s)` builds both
  from `Trial` objects.  `CLDSConfig` needs `state_dim` and a
  `dynamics_basis`: `PeriodicBasis` (angles), `IntervalBasis` (bounded
  variables), `ProductBasis` (several columns) or `ConstantBasis`.
- **Spike counts.**  `CLDSConfig(..., observation_model="poisson")` takes raw
  counts (`transform="count"` in the adapter).  The state posterior is the
  best Gaussian approximation, so likelihoods are lower bounds and are not
  comparable with the Gaussian model's.  Prefer it for sparse spikes.
- **What to compare.**  State coordinates are arbitrary: use
  `eigenvalues(u)`, `log_likelihood` and `co_smooth` across fits, not raw
  `A(u)` or `C(u)`.  Always fit a `ConstantBasis` baseline.
- **Provenance.**  Written from the paper.  The authors' repository had no
  license when this was added; do not copy from it.  The Poisson model is
  not in the paper.
- **Not included.**  Missing data, spike history, uncertainty on the
  parameters.  Details in
  [`docs/extras/latents_clds.md`](docs/extras/latents_clds.md).

---

### 5.7 Point-process state-space EM (`PP_EM` / `PPLFP_EM`)

`DecodingAlgorithms.PP_EM` (point-process observations) and
`DecodingAlgorithms.PPLFP_EM` (point process plus a Gaussian "LFP" channel
`y = C x + alpha + noise`) fit a linear-Gaussian state `x_k = A x_(k-1) + w`
with each cell's log intensity `mu + beta' x_k + gamma' H_k` (`H_k`: spike
counts in history windows).  Each family has `*_EStep` (filter, smoother,
sufficient statistics, expected complete-data log-likelihood), `*_MStep`,
`*_ComputeParamStandardErrors` and `*_EMCreateConstraints`; the
`mPPCO_*` names are MATLAB's deprecated aliases of `PPLFP_*`.  They mirror the
repaired MATLAB of nSTAT PR #135 (`fix/pp-em` @ `aa88a2b`, pending upstream
merge), checked against MATLAB gold for every E-step, the GLM M-step and the
drivers end to end (`tests/test_em_drivers_matlab_gold.py`).

```python
import numpy as np
from nstat import DecodingAlgorithms

# Simulate a 2-state AR(1) latent driving 3 Poisson cells (1 ms bins).
rng = np.random.default_rng(0)
K, delta = 600, 0.001
A = np.array([[0.98, 0.02], [-0.03, 0.96]])
Q = np.diag([0.01, 0.02])
x = np.zeros((2, K))
for k in range(1, K):
    x[:, k] = A @ x[:, k - 1] + np.sqrt(np.diag(Q)) * rng.standard_normal(2)
beta = np.array([[0.9, -0.7, 0.5], [0.4, 0.8, -0.6]])
mu = np.log(np.full(3, 60 * delta))
dN = (rng.random((3, K)) < np.exp(mu[:, None] + beta.T @ x)).astype(float)

np.random.seed(1)  # the EM Monte Carlo draws from NumPy's global stream
cons = DecodingAlgorithms.PP_EMCreateConstraints(mcIter=50)  # defaults, fewer SE draws
(xK, WK, Ahat, Qhat, muhat, betahat, gammahat, x0hat, Px0hat,
 IC, SE, Pvals, nIter) = DecodingAlgorithms.PP_EM(
    dN, A, Q, mu + 0.3, 0.5 * beta, "poisson", delta, PPEM_Constraints=cons)
```

**Defaults and why.**
- Constraints (`PP_EMCreateConstraints()`, `PPLFP_EMCreateConstraints()`):
  `EstimateA=1, AhatDiag=0, QhatDiag=1, QhatIsotropic=0` (PPLFP also
  `RhatDiag=1, RhatIsotropic=0`), `Estimatex0=0, EstimatePx0=0`,
  `Px0Isotropic=0, mcIter=1000, EnableIkeda=0`.  x0 / Px0 are fixed because
  the Px0 update is a single-sample estimate that collapses to ~0 after one
  iteration, which sends the log-likelihood to +Inf and stops EM.
- `MstepMethod='NewtonRaphson'`: a Monte Carlo Newton step on the expected
  complete-data log-likelihood (50 state draws, at most 99 steps per
  parameter group).  `'GLM'` (a regression of the spikes on the smoothed
  *means*, ignoring their covariance) inflates beta and drifts; it is kept
  for explicit use, and emits a `GLMPlugInWarning` once per `PP_EM` /
  `PPLFP_EM` call (mirrors MATLAB's `nSTAT:EM:glmPlugIn`, nSTAT PR #138) --
  a direct `PP_MStep`/`PPLFP_MStep` call with `MstepMethod='GLM'` also
  warns once.  Any other value raises `ValueError`.
- `x0 = 0`, `Px0 = 1e-9 I`.  With `gamma` given and `windowTimes` omitted
  there is one history window per coefficient,
  `windowTimes = 0:delta:size(gamma,1)*delta`; a nonzero shared
  `numWindows x 1` column is used for every cell; `gamma = 0` means no
  history.  History is counted on the `delta` grid.

**What the outputs mean.**
- EM runs on an internally whitened state (`Tq = inv(chol(Qhat0, 'lower'))`;
  `Qhat0` must be positive definite); every returned estimate is on the
  original scale.  With a non-diagonal `Qhat0` (`Rhat0`), `QhatDiag = 1`
  (`RhatDiag = 1`) means diagonal in the whitened frame (as in MATLAB).
- EM stops on the first log-likelihood decrease, a change below 1e-3, a
  parameter change below 1e-3, a non-finite E-step log-likelihood (before
  the M-step) or 100 iterations, and returns the best finite iterate.
  Because the M-step is Monte Carlo, *when* it stops varies from run to run
  (6 to 11 iterations over seeds on the same data, in MATLAB and Python), and
  if EM is still moving the estimates depend on that iteration more than on
  the draws.
- `IC.llcomp` is the expected complete-data log-likelihood at the returned
  estimates (what `PP_EStep` / `PPLFP_EStep` returns there), `IC.llobs` its
  observation term; AIC / AICc / BIC count a full Q (R) by all d^2 entries.
- `SE` / `Pvals` come from the observed information (complete information
  minus a Monte Carlo missing information, McLachlan & Krishnan eq. 4.7),
  projected with MATLAB's `nearestSPD`; only the diagonal blocks of the
  complete information are kept, so they are per-block conditional SEs.
  P-values are two-sided z-tests.  Python **always** computes them (MATLAB
  only when requested), which dominates run time at `mcIter = 1000` (about
  4.5 s of a 6.2 s `PP_EM` fit at N = 800, C = 4); lower `mcIter` to speed up,
  but the SEs get noisy: at `mcIter = 100` the beta SEs varied by 10 to 60 %
  between seeds on the gold cases, at 1000 (`PPLFP_EM`) every SE by <= 3 %.
- Reproducibility: `np.random.seed(s)` (or
  `nstat.extras.matlab_rng.seeded_global_rng(s)`) makes a fit
  bit-reproducible.  MATLAB's `randn` stream is not reproduced, so Python and
  MATLAB fits agree only within the Monte Carlo spread.

**Known limits.**
- A history window with no spike after a spike in it (a "separated" window,
  common with a refractory cell and short windows) has no finite estimate:
  each Newton step moves its coefficient by -1 (at most 99 per EM iteration)
  until `exp()` underflows (about -743), as in MATLAB, so where it ends depends
  on when EM stops (about -397 after 6 iterations, the underflow after 10 or
  more on the gold case).  MATLAB's SE pass never returned there before nSTAT PR #137;
  both now return: once the coefficient's information is exactly 0 the observed
  information is singular, the SEs come from its pseudo-inverse, and every
  parameter in its null space gets `SE` and `Pvals` NaN, with a
  `RuntimeWarning` naming them (e.g. `gamma[0, 1]`); before the underflow the
  SE is finite but huge (about 1e86 at -397).  Check that every cell has
  spikes in every window.
- `EnableIkeda = 1` is not ported in `PP_EM` (raises).
- A full R (`RhatDiag = 0`) is a Python extension in the SE pass (MATLAB
  errors there).
- The binomial GLM M-step (`'BNLRCG'`) differs from MATLAB's truncated
  conjugate-gradient fit by ~1e-4 and is not a mirror on rank-deficient
  designs.
- SE.x0 / SE.Px0 have no analytic check on either side.  The `KF_EM` family
  mirrors this same repair (nSTAT PR #138, merged upstream): its Monte Carlo
  draws, whitening and SE/IC scale consistency, R's own IC parameter-count
  flags, and the singular-observed-information hang are fixed the same way
  as PP/PPLFP's; see `parity/matlab_defects.yml` and
  `tests/test_kf_em_matlab_pr138_mirror.py`.  Unlike PP_EM/PPLFP_EM, `KF_EM`'s
  E-step and M-step are both closed-form, so its stopping iteration is
  deterministic for a fixed problem (not random run to run).

## 6. Data flow patterns

### Typical workflow

```
spike times (np.ndarray, seconds)
        │
        ▼
   nspikeTrain ────► nstColl  ─┐
                                ├─► Trial ──► Analysis.GLMFit ──► FitResult
   covariate arrays             │                                       │
        │                       │                                       ▼
        ▼                       │                              FitResSummary
   Signal/Covariate ──► CovColl ┘                                  (aggregate)
        │
        ▼
   TrialConfig ──► ConfigColl
```

### Decoding workflow

```
FitResult (per cell)  ─────► DecodingAlgorithms.PPDecodeFilterLinear
spike trains (ensemble) ───►        │
state model (A, Q)        ───►      ▼
                              decoded state x(t), CI W(t)
```

---

## 7. Conventions and gotchas

- **Class names use MATLAB-style camelCase** (`nspikeTrain`, `nstColl`,
  `CovColl`) — the lowercase initials of `nspikeTrain` / `nstColl` are
  intentional and preserved.
- **Method names** also follow MATLAB style (`GLMFit`, `computeKSStats`,
  `setMinTime`). Python-style aliases exist in some cases but not all.
- **Time axis**: all time vectors are in **seconds**. `sampleRate` is in Hz.
- **Spike times** are stored in seconds and **sorted on construction**.
- **`MATLAB-colon equivalence`**: when reproducing MATLAB `start:step:stop`,
  use the `_matlab_colon` pattern (compute element count from
  `floor((stop-start)/step)+1`, then `start + np.arange(n)*step`).
  `np.arange` accumulates float error and can produce off-by-one length.
- **Figures**: `apply_plot_style(fig, style="modern")` mutates the figure
  in place; `apply_plot_style(fig, style="legacy")` is a no-op. The
  paper-example scripts default to `legacy` to preserve strict figure
  parity; pass `--plot-style modern` to opt into readability formatting.
- **The figure tree is consolidated under `docs/figures/`**. The legacy
  `examples/paper/figures/` duplicate tree was removed — paper scripts
  now write only to `docs/figures/exampleNN/`.
- **`__init__.py` does some `__class__` patching** to allow
  `nstat.SignalObj.SignalObj` to coexist with `nstat.SignalObj`. This is
  invisible at runtime but may confuse static analyzers (mypy/pyright).
- **CI is at `.github/workflows/ci.yml`**; the `paper-gallery-artifacts`
  job enforces that the committed PNG set matches `examples/paper/manifest.yml`.

---

## 7.5 Keeping `README.md` current

The README is the user-facing landing page on GitHub and PyPI.  When
you commit anything that touches the surface README references, verify
the README is still accurate **before** you commit.

**Triggers** — if you change any of these, re-read `README.md`:

- ANY file path under `docs/`, `examples/`, `notebooks/`
- Anything in `nstat/__all__` (rename / add / remove)
- `pyproject.toml` (version, dependencies, entry points)
- `CITATION.cff`
- ANY image under `docs/figures/`
- A workflow name in `.github/workflows/` (the CI badge URL embeds it)

**Local check** (one command, ~1 second):

```bash
make readme-check    # or: python tools/check_readme_links.py
```

The checker validates three things:

1. Every Markdown intra-repo link (`[text](path)`) resolves to an
   existing file.
2. Every Markdown image (`![alt](path)`) resolves.
3. Every `from nstat import X` / `import nstat.X` inside a fenced
   ```` ```python ```` block imports cleanly.

**CI enforcement.** Two workflows gate this:

- `.github/workflows/readme-check.yml::readme-intra` — **hard gate**.
  Runs the same script.  Blocks PRs that introduce broken intra-repo
  links, missing images, or stale imports.
- `.github/workflows/readme-check.yml::readme-external` — **advisory**.
  Uses `lychee` to check external URLs (PyPI, GitHub, DOI, lab
  websites).  Failures show as yellow check-runs but do NOT block —
  external links fail for transient reasons (rate limits, CDN hiccups).

**What the checker does NOT catch.** Section anchors (`[foo](file.md#section)`)
— GitHub's heading-slug algorithm is implementation-specific, and the
benefit-to-flakiness ratio of validating them is poor.  If you rename
a section, grep for the old anchor manually:
`grep -rn "#old-anchor-name" *.md docs/`.

---

## 7.6 Keeping helpfiles current

The "helpfiles" of `nstat-python` (the Python analogue of MATLAB's
`helpfiles/*.m`) are the hand-maintained documentation surfaces that
explain how to *use* the package — not just docstrings, which are tied
to symbols.  These can silently lag the public API when contributors
add new symbols.

**Two enforcement layers:**

1. **Sphinx autosummary** (zero-maintenance).  `docs/api.rst` is now
   auto-generated from `nstat.__all__` (and `nstat.extras.__all__` when
   present) by the `sphinx.ext.autosummary` extension.  Adding a name
   to `__all__` automatically makes it appear in the API reference on
   the next docs build.  No manual update needed.

2. **`tools/check_helpfile_freshness.py`** (catches the rest).  For
   every symbol in `nstat.__all__` (and `nstat.extras.__all__`):
   - Asserts the symbol name appears in `AGENT_GUIDE.md` (any prose
     context).
   - If the symbol is a class (per `inspect.isclass`), asserts it also
     appears in `docs/ClassDefinitions.md`.

**Out of scope for the checker:**

- `PORTING_MAP.md` — frozen snapshot; only updated on genuine
  MATLAB↔Python parity refreshes, not on Python-only additions.
- `notebooks/` — tracked separately by `parity/notebook_fidelity.yml`.

**Local check** (~1 second):

```bash
make helpfile-check
# or:
python tools/check_helpfile_freshness.py
```

**CI enforcement.**  `.github/workflows/helpfile-check.yml` runs the
same checker on every PR that touches `nstat/__init__.py`, `nstat/**/*.py`,
`docs/`, or `AGENT_GUIDE.md`.  Hard gate — blocks PRs that introduce
undocumented `__all__` additions.

---

## 7.7 Core vs `nstat.extras` — where new code goes

The package has two namespaces with different stability contracts:

- **`nstat.*`** (core) — MATLAB-parity contract.  Stable.  Every symbol
  here mirrors something in upstream MATLAB nSTAT.  Removals / renames
  require a major-version bump.
- **`nstat.extras.*`** — Python-only extensions.  Opt-in.  Free to evolve.
  Minor-version releases may add / rename / remove extras symbols.

**Decision rule for new code:**

| If the feature... | It goes in... |
|---|---|
| Exists in MATLAB nSTAT (`.m` source file) | `nstat/` (core) |
| Has a `parity/manifest.yml` entry | `nstat/` (core) |
| Is Python-only with no MATLAB counterpart | `nstat/extras/` |
| Depends on libraries outside core deps (PyTorch, SpikeInterface, MNE, Neo, …) | `nstat/extras/` |
| Uses Pythonic snake_case where the MATLAB-style would clash | `nstat/extras/` |
| Is experimental — API may break across minor releases | `nstat/extras/` |
| Wraps an external library to make it work with `nstat.*` | `nstat/extras/` |

**Examples:**

- `LinearCIF` → **core**.  Mirrors MATLAB v1.4.0's `LinearCIF.m`.
- A hypothetical `nstat.extras.spikeinterface_bridge` → **extras**.  No
  MATLAB counterpart; depends on the SpikeInterface package.
- A new Pillow raised-cosine basis (per `parity/integration_opportunities.md`)
  → **extras** initially; could later migrate to core if MATLAB adopts
  the same basis family.
- A PyTorch-based deep-learning decoder bridge → **extras**.  No MATLAB
  counterpart; heavy PyTorch dependency.

**Optional dependencies for extras.**  Each `nstat.extras.X` module
declares its optional dep in `pyproject.toml` under
`[project.optional-dependencies]`.  Install via:

```bash
pip install nstat-toolbox[spikeinterface]
pip install nstat-toolbox[all-extras]   # the lightweight groups only
```

`all-extras` deliberately excludes `dynamax`, `clusterless`, `spatial-gp`,
`hawkes`, `dpp`, `latents` and `numba` (install size / opt-in
acceleration); install those individually.  Each extras bridge should
import its optional dependency lazily inside the function that needs it
(see `nstat.extras._lazy.require_optional`) and raise a clear, actionable
`ImportError` with the `pip install` hint when it is missing.

### 7.7.1 `nstat.extras._numba_kernels` — opt-in Numba JIT (v0.5.6+)

Activated transparently when `pip install nstat-toolbox[numba]` is
satisfied. Routes `DecodingAlgorithms.PPDecodeFilterLinear` and
`DecodingAlgorithms.kalman_filter` per-step loops through JIT'd
kernels. Public API unchanged.

```python
# No code change needed at the call site:
from nstat import DecodingAlgorithms
# If numba is importable, the JIT path runs automatically.
# Otherwise the pure-Python path runs (identical results).
```

Bit-equivalence is preserved (`@numba.njit(cache=True, fastmath=False)`)
and dual-mode tests exercise both Numba and pure-Python paths in CI.
Speedups on the maintainer's M2 Max baseline:

| Path | Pure-Python | Numba | vs MATLAB |
|---|---:|---:|---:|
| `PPDecodeFilterLinear` (10k steps, 2-state) | 0.231 s | 0.006 s | **14× faster** |
| `kalman_filter` (1k steps, 4-state) | 0.013 s | 0.0004 s | **20× faster** |

### 7.7.2 `nstat.extras.matlab_rng` — MT19937 RNG-stream parity (v0.5.6+)

For Monte Carlo paths where matching MATLAB's RNG stream matters
(`PPLFP_MStep`, `PPLFP_EM`, `v9_PPSS_EM` Case C drift entries).  The EM
Monte Carlo of the `PP_*` and `PPLFP_*` routines draws from NumPy's global
stream, so `seeded_global_rng(s)` -- or plain `np.random.seed(s)` --
reproduces it bit for bit (MATLAB's own draws are not reproduced, see below).

```python
from nstat.extras.matlab_rng import MatlabRNG, seeded_global_rng

# Bit-equivalent to MATLAB rand under matching seed:
r = MatlabRNG(42)
u = r.rand(3)              # matches MATLAB rand(1,3) under rng(42)
n = r.randn(3)             # Box-Muller from same MT stream (deterministic)

# Context manager: seeds NumPy global state + monkey-patches default_rng:
import numpy as np
with seeded_global_rng(42) as rng:
    a = np.random.randn(3)      # deterministic
    g = np.random.default_rng() # also deterministic
```

**What's bit-equivalent to MATLAB:** the MT19937 state after seeding
and the uniform `rand()` stream. **What's not bit-equivalent:** `randn`
— MATLAB uses Ziggurat (R14sp1+), Python's `MatlabRNG.randn` uses
Box-Muller from the same MT stream. Statistically identical
distribution; not bit-identical values. A Ziggurat port is on the
backlog if any recipe needs strict MC parity.

**Independence.**  The "no MATLAB-repo coupling" rule applies equally to
`nstat.extras.*`.  Extras may depend on any *Python* package but must
not introduce runtime dependencies on the MATLAB nSTAT repository
beyond the sanctioned `matlab.engine` bridge in `nstat.matlab_engine`.

### 7.7.3 `nstat.extras.continuous_cif` — continuous-time CIF simulator (v0.6.0+)

Native-Python port of the MATLAB Simulink model
`PointProcessSimulationCont.slx` — the continuous-time companion to the
discrete `PointProcessSimulation.slx` (which `CIF.simulateCIF` already
mirrors). It has zero MATLAB-side callers, so this is a Python-only
`nstat.extras` enhancement, not a core-parity obligation.

```python
import numpy as np
from nstat.extras.continuous_cif import simulate_cif_continuous

Ts = 0.001
t = np.arange(5000) * Ts
u_stim = np.sin(2.0 * np.pi * 1.0 * t)
u_ens = np.zeros_like(t)

stim_filter = (np.array([1.5]), np.array([0.05, 1.0]))  # continuous lowpass S(s)
hist_filter = (np.array([-4.0]), np.array([0.01, 1.0]))  # continuous inhibitory H(s)

result = simulate_cif_continuous(
    -4.0, stim_filter, 0.0, hist_filter, (t, u_stim), (t, u_ens),
    Ts=Ts, simType="binomial", seed=0,
)
result.spikes.spikeTimes   # realised spikes
result.rate_hz             # lambda_delta / Ts
```

The stimulus/ensemble filters `S`/`E` are integrated as genuinely
continuous LTI systems via `scipy.signal.lsim`; the self-history filter
`H` is discretized to the bin grid via `scipy.signal.cont2discrete`
(zero-order hold) and stepped once per bin. Validation splits along the
only source of stochasticity: with `H = 0`, `eta`/`lambda_delta` are
bit-close deterministic and validated against the MATLAB gold fixture
`tests/parity/fixtures/matlab_gold/cif_cont_lambda.mat`; with `H != 0`,
validation uses injected `uniform_values` for exact reproducibility
(MATLAB's DSP Random Source RNG is not reproducible in NumPy). See
`docs/extras/continuous_cif.md` and
`examples/extras/continuous_cif_demo.py` for the full usage guide and a
runnable demo.

---

## 8. Where to look when stuck

| Question | First place to check |
|---|---|
| Does method X exist? | `python -c "import nstat; help(nstat.ClassName)"` |
| Is method X ported from MATLAB? | [PORTING_MAP.md](PORTING_MAP.md) |
| Is there a known bug? | [AUDIT_REPORT.md](AUDIT_REPORT.md) §1–2 |
| Does my output match MATLAB? | [AUDIT_REPORT.md](AUDIT_REPORT.md) §4 + [parity/report.md](parity/report.md) |
| How is class X used? | `examples/paper/example0X_*.py`, [docs/PaperOverview.md](docs/PaperOverview.md), [docs/ClassDefinitions.md](docs/ClassDefinitions.md) |
| Where is the data? | `nstat-install --download-example-data always`, then `ensure_example_data()` |
| What changed lately? | `git log --oneline -20`, or [parity/report.md](parity/report.md) generation date |
| Where do figures go? | `docs/figures/exampleNN/*.png` (canonical) |
| How do I run tests? | `pytest -q`, or `pytest -q -k "test_repo_layout or test_api_surface"` for smoke |

---

## 9. Sanity checks before reporting results

When an agent uses nSTAT to produce a scientific result, verify:

1. **Sample rate consistency** — every `nspikeTrain`, `Covariate`, and
   `Trial` should agree on `sampleRate`. Mixing rates triggers automatic
   resampling that may not be what you want (see §5.3 footgun on `getNST`).
2. **Time bounds** — call `getTime()` / `nspikeTrain.spikeTimes.min()` to
   confirm `minTime`/`maxTime` cover your analysis window. The
   `setMaxTime` off-by-one (§5.3) means you may be dropping the boundary
   sample.
3. **KS goodness-of-fit** — for GLMs, always call
   `fit_result.computeKSStats()` and verify the KS statistic is below the
   95% CI band. A passing AIC/BIC alone is not sufficient.
4. **Lambda signal sanity** — `fit_result.lambda_signal.getData()` should
   be strictly positive. If it isn't, the Newton iteration likely failed;
   check `fit_result.b` for `NaN`.
5. **For decoding**: confirm the state covariance `W` is positive
   semi-definite at each timestep. Negative diagonals indicate numerical
   blow-up in the PPAF updates.
6. **Reproducibility** — runs are NOT seeded by default. For reproducible
   simulations, set `np.random.seed()` BEFORE calling any nSTAT simulator
   (the package uses legacy NumPy RNG, not `default_rng`).

---

## 10. When in doubt

- The README at the repo root is the canonical user-facing introduction.
- The paper at [DOI:10.1016/j.jneumeth.2012.08.009](https://doi.org/10.1016/j.jneumeth.2012.08.009)
  describes the underlying methods.
- The MATLAB reference toolbox is at https://github.com/cajigaslab/nSTAT —
  if behaviour disagrees with this Python port, MATLAB is the gold
  standard except for the cases listed in [AUDIT_REPORT.md](AUDIT_REPORT.md)
  §1 (MATLAB bugs fixed in Python).
- The lab websites:
  - https://www.neurostat.mit.edu (Neuroscience Statistics Research Lab)
  - https://www.med.upenn.edu/cajigaslab/ (RESToRe Lab)

---

*This file is intended to be loaded into the context of an AI agent
before it begins work with `nstat-python`. Keep it as short as practical so it
fits in a typical context window alongside actual code.*
