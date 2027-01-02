# Release Notes

## Unreleased

Corrected long recordings, KS tests and fit results. **Results change. Run your
analysis again if you used one of these:**

- a recording of more than a million time bins (1000 s at 1 kHz), or a sample
  rate whose bin width is not a short decimal, such as 30, 60, 300 or 512 Hz
  (wrong since v0.2.0)
- KS tests, and the plots of the autocorrelation and the sequential correlation
  (wrong since v0.5.0)
- a trial with a validation window, `evalLambda`, `getSubsetFitResult`, or a
  `FitResult` over several trials
- `getDiffAIC`, `getDiffBIC`, `getDifflogLL`, `boxPlot` or
  `computeGrangerCausalityMatrix` (wrong since v0.5.0)

In other recordings, the coefficients, AIC and BIC of fits that converged do
not change.

nSTAT for MATLAB has the first fault too: the limit of a million bins since
v1.4.0, and the rounded bin width since 2017. It is not corrected there yet.

**Fixed** (library)

- `getSigRep` keeps the spikes on the time grid of the covariates. It rounded
  the bin width first (30 Hz: 0.0333 s) and made a million bins at most. The GLM
  then fitted the spikes to covariates from another moment, up to minutes away.
  With a true effect of 1, the fit gave 0.01 for 1100 s at 1 kHz and 0.06 for
  1400 s at 30 Hz. It now gives 0.96 to 0.99. `GLMFit` hid the fault, because it
  cut the spikes and the design matrix to the shorter length; it now stops with
  a `ValueError`. The error comes from the MATLAB source.
- The KS test for discrete time adds up the right bins. It counted the bin of a
  spike itself and left out the bin of the next spike. The difference is large
  where the rate changes from bin to bin: for simulated bursting neurons, the
  test rejected the true model in 69% of the cases, and now in 4%. Coefficients,
  AIC and BIC do not depend on it. This error was only in Python.
- The goodness of fit of a `FitResult` over several trials uses the spikes of
  all trials, as in MATLAB. It compared the rate of all trials with the spikes
  of the first one.
- `fit_poisson_glm` starts where MATLAB's `glmfit` starts. It started at zero
  coefficients. With an offset such as `log(bin width)` the first step was then
  far too long, and the fit could end after 120 steps at a useless point, with
  `converged=False` and no warning. It also ends when a step can gain no more
  likelihood, so a covariate without any spike, such as a history window after
  a refractory period, no longer takes 120 steps. Negative counts raise a
  `ValueError`.
- Selectors that count from 0, the rest of the change in v0.5.0. These took the
  neighbor of the item that was asked for: `getDiffAIC`, `getDiffBIC`,
  `getDifflogLL`, `boxPlot`, the legend of `plotCoeffs`, `Signal.sub_signal`,
  `setPlotProps` and `clearPlotProps`, and the defaults of `getSpikeVector` and
  `getEnsembleNeuronCovariates`. These stopped with an `IndexError`: every
  analysis of a trial with a validation window, `computeGrangerCausalityMatrix`,
  `getSubSignalsWithinNStd`, `setEnsCovHist` for one neuron, and the sum of two
  covariates of which one has a confidence band. The signed Granger matrix was
  zero or had its signs from another neuron. **Check your own code:**
  `getDiffAIC(1)` now compares with the second model. It compared with the
  first one; that is `getDiffAIC(0)`.
- `evalLambda` without history columns, for a model with history, took the
  first covariate for the constant (279 Hz where the model gives 13 Hz in our
  test), and for binomial fits it left out the logistic function.
- The log-likelihood of the validation window uses the spikes of that window. It
  used spikes from the training window. `fit.validation` is no longer empty.
- `getSubsetFitResult` keeps the rate of the models that you select; it always
  kept the one of the first. After it, and after `mergeResults`,
  `FitResSummary` showed a KS statistic of 0.
- `DTCorrection=0` switches the correction of the KS test for discrete time off.
  It had no effect.
- `plotResults` and `plotResidual` draw the residual over windows of 10 ms, the
  default of MATLAB. They used single time bins, and then the residual of a bad
  model looks like the one of a good model.
- `plotCoeffs` and `plotResults` leave out coefficients with a standard error
  of 100 or more, as in MATLAB. One of them was enough to hide all others.

**Fixed** (examples and notebooks)

- Paper Example 2 (whisker stimulus: `run_experiment2`, the notebooks
  `nSTATPaperExamples` and `ExplicitStimulusWhiskerData`) follows MATLAB's steps
  with nSTAT's own analysis. It did not shift the stimulus by its lag, and its
  fits did not converge (AIC 1.6e12, rates of 1e8 Hz). The lag is now 119 ms, as
  in MATLAB (it was 386 ms). The AIC is 7670 for a constant rate, 5866 with the
  stimulus and 5699 with the spike history. The KS statistics are 0.31, 0.07 and
  0.04, so only the last model passes (limit 0.044).
- `AnalysisExamples2` (a recording of 1400 s at 1 kHz) shows the place fields
  that MATLAB published until February 2026. It takes about two minutes instead
  of eight.
- The goodness of fit in `example03_psth_and_ssglm.py` uses the spikes that the
  two models were fitted to. It used the first of 50 trials of another
  simulation. As in MATLAB, the PSTH fails the KS test and the state-space GLM
  passes it.
- `AnalysisExamples` computes its KS plot as MATLAB's page does.
- The rasters of `DecodingExample`, `DecodingExampleWithHist` and
  `NetworkTutorial` show all neurons; one was outside the axes. The arrows in
  the network diagram point from the neuron that acts to the one it acts on.
  `nstCollExamples` shows the neurons that its text names.
- The figures of 12 notebooks and four paper examples are renewed, and their
  captions describe what they show. Many captions described older figures.

**Fixed** (notebook `nSTATPaperExamples`; `run_experiment5`, `run_experiment5b`
and `run_experiment6`)

- Examples 5 and 5b decode with the point-process adaptive filter
  `PPDecodeFilterLinear`, as in MATLAB. They fitted a linear regression to the
  true signal and tested it on the same samples. In 40 simulated populations of
  Example 5 the RMS error is 0.19 to 0.45 with the filter and 0.55 to 0.69 with
  the regression; the stimulus itself has an RMS of 0.71.
- Example 5b decodes the same reach as MATLAB, with and without its target, for
  20 simulated populations. Before, the hand followed another path, and the
  "goal" decode used half of the cells and no target. The RMS errors in x and y
  are 1.0 and 0.5 cm with the target and 2.5 and 3.0 cm without it. Before, they
  were as large as the movement itself. `run_experiment5b` has a new argument
  `n_sims`, 20 instead of 30 cells by default, and more results.
- The 95% band of the hybrid example comes from the covariance of the filter. It
  had the same width everywhere, taken from the error of the decode.

The script `examples/paper/example05_decoding_ppaf_pphf.py` used the filters
already and has not changed.

## v0.8.0 — 2026-12-31

Corrected state-space GLM. **Results change. Run your fits again if you used
`ssglm`, `ssglmFB`, `PPSS_EM`, `PPSS_EMFB`, `ComputeStimulusCIs`,
`computeSpikeRateCIs` or `computeSpikeRateDiffCIs`.** Estimates of `psthGLM`
move a little, because of the edges of its pulses.

nSTAT v1.8.0 for MATLAB has the same corrections (cajigaslab/nSTAT#150).

**Fixed** (`DecodingAlgorithms`, state-space GLM)

- `PPSS_EM` no longer stops too early. It ended as soon as the expected
  complete-data log-likelihood fell. That value leaves out the second term of
  Eq. A6 in Czanner et al. (2008), and it falls at once when the variance
  between trials has to grow from its start value. EM then returned the start
  value after two or three steps, so changes across trials came out too small.
  The loop now ends when the parameters settle and returns the step with the
  highest log-likelihood of the observed spikes (Eqs. A6-A7). In 25 simulated
  neurons whose log rates changed by an SD of 0.3 per trial, with EM started
  at 0.1, the median estimate was 0.10 before and is 0.26 now. The error comes
  from the MATLAB source.
- EM estimates the state before trial 1, as in Czanner et al. (2008). It stayed
  at the mean of all trials, and this pulled the first trials towards that mean.
  In a simulated neuron whose rate rose from 10 to 40 spikes/s over 50 trials,
  trial 1 came out at 23 spikes/s, and the rate seemed to fall over the first
  ten trials. Trial 1 now comes out at 14 spikes/s, and the rate rises. The error
  comes from the MATLAB source.
- `ssglm` and `ssglmFB` take their start values from all trials together, as
  MATLAB does. They took them from trial 1 alone. A basis function without a
  spike in trial 1 started at a rate near zero, and EM could run away from there:
  with 20 trials, 25 basis functions and 10 to 40 spikes/s, the estimated rates
  reached 1e19 spikes/s. This error was only in Python.
- `estimateVarianceAcrossTrials` treats each basis function on its own. It
  filled up the values of the basis functions with fewer spikes with zeros, so
  their variances came out too large. This error was only in Python.
- The confidence bands have the right width in every trial. The three
  functions for bands drew the states with the wrong triangular factor of their
  covariance over trials. The bands were too wide in the first trials and too
  narrow in the last ones. In a simulated neuron with 40 trials, the log rate
  was drawn with an SD of 0.22 instead of 0.14 in trial 1, and of 0.15 instead
  of 0.28 in trial 40. Comparisons between trials changed with them. This error
  was only in Python.
- EM finds the history coefficients of binomial fits. A wrong second derivative
  in `PPSS_MStep` made its steps far too small, so the coefficients stayed at
  their start value. Poisson fits had the right one. In fits of both types, the
  coefficients stayed at zero when all of them started there.
- The standard errors in the `FitResult` are right. `ssglm` reported 1 for every
  variance and history coefficient. `ssglmFB` used `estimateInfoMat`, which had
  wrong powers of the variance between trials and the same wrong second
  derivative for binomial fits: in simulated data the standard errors of `Q`
  were 3 to 30 times too small, and those of binomial history coefficients about
  20 times. They now agree with the curvature of the log-likelihood. The standard
  error is NaN where the log-likelihood does not curve down, because it is highest
  at a variance of zero or because the spikes do not determine the variance.
  Before, the root of the absolute value of a negative number was reported.
- `dev`, `AIC`, `BIC` and `logLL` in the `FitResult` come from the rates at the
  estimated states, as for every other GLM, so a state-space GLM can be compared
  with a PSTH model. Before, `ssglm` included the log-likelihood of the states,
  and a Poisson fit lacked a constant of twice the number of spikes.
- `ssglm` and `ssglmFB` work with four or five trials. They stopped with "SVD
  did not converge".
- `PPSS_EMFB` returns the states, variances and history weights of its best
  pass. The states came from the last pass before.
- The log-likelihood of `PPSS_EStep` no longer becomes infinite when there are
  many basis functions with small variances.
- Fits with a history window that never holds a spike, such as a refractory
  period, take a fraction of the time (6 instead of 48 seconds in our example).
  The estimates are the same.
- `PPSS_EM` and `PPSS_EMFB` return the log-likelihood of the observed spikes as
  `logll`. `PPSS_EM` returns the whole parameter history; it kept the last ten
  steps before, out of order.
- The pulses of `generateUnitImpulseBasis` hold the same samples as in MATLAB. A
  sample on the edge between two pulses could fall into the pulse before, because
  `3 * 0.2` is slightly above 0.6 in floating point. This moves estimates of
  `psthGLM` and of the state-space GLM a little. From the same simulated spikes,
  `ssglm` now gives the estimates, log-likelihood, AIC and BIC of nSTAT with the
  same corrections in MATLAB R2026a, to 1e-4 for Poisson fits.
- Paper Example 3 reports the right learning trial. It gave the trial before the
  first one whose rate differs from trial 1, because it counted trials from 0.
  With the corrected bands the figure shows trial 7; it showed 13. The number
  depends on the simulated spikes: ten other simulations gave trials 6 to 13,
  and the figure of the MATLAB toolbox shows trial 14.

**Fixed** (example data)

- `NSTAT_DATA_DIR` works with a read-only copy of the example data, such as
  one that a lab shares. `ensure_example_data` stopped with a
  `PermissionError`, because it writes a small note into the folder the first
  time.

## v0.7.0 — 2026-12-27

Corrected point-process decoding. **Results change. Run your analysis again
if you used one of these:**

- any decoder with a reach target (`yT`)
- `PPHybridFilterLinear`, `PPHybridFilter`, `PPDecodeFilter` or
  `PP_fixedIntervalSmoother` with three or more states of different scale,
  such as position, velocity and acceleration (wrong since v0.5.6)
- `PPDecodeFilter`, `PPHybridFilter` or `fit_place_field_decoder` with
  `decode_filter="nonlinear"`, for place fields and for binomial CIFs
  (wrong since v0.2.0)
- the border correction, `fit_thomas` or `fit_matern_cluster` in
  `nstat.extras.spatial`

The decoders now agree with MATLAB R2026b. nSTAT v1.7.0 for MATLAB has the
same correction for reach targets. The other errors were only in Python.

**Added** (`nstat.extras.latents`)

- `fit_clds`: conditionally linear dynamical systems (CLDS; Geadah et al.
  2025) for Gaussian observations. The dynamics of the latent state are
  linear given a covariate that you measured, such as heading or reach
  angle, and vary smoothly with it. It needs only NumPy and SciPy. So far it
  has been tested on simulated data only. (#283)

**Fixed** (`DecodingAlgorithms`, only when a reach target `yT` is given;
results change)

- All four decoders count the pull toward the target once. Each prediction
  used a transition matrix that already holds the pull, and then added the
  pull and its covariance again. The prior given the target also left out
  `A`. The error comes from the MATLAB source, where it dates from 2013; the
  same correction is in cajigaslab/nSTAT#145. It is not in the paper
  (Srinivasan et al. 2006), which gives two equal forms, `A x + u` and
  `B x + f`: the code added `u` to `B x`. Both toolboxes follow Eq. 2.16 as
  corrected in the erratum of the paper (Neural Comput 24:1106-1107, 2012,
  doi:10.1162/NECO_c_00279). Without informative spikes the decoders now
  return the exact distribution of the path given the target.
- In paper Example 5 the target made decoding worse. Now it helps. Position
  error (RMS) over 20 simulated reaches: 1.07 cm with the target and 3.61 cm
  without it for the adaptive filter (5.06 cm with the target before),
  0.53 cm and 1.29 cm for the hybrid filter until the hand arrives (4.39 cm
  before).
- `PPHybridFilter` uses `yT` and `PiT`. It used to discard them without
  warning. The update stays CIF-based, so nonlinear intensities work with a
  target. `estimateTarget=1` now raises `NotImplementedError`, as in
  `PPHybridFilterLinear`, and `PiT` or `estimateTarget` without `yT` raises
  `ValueError`.
- `PPDecodeFilter` with a target evaluates its CIF objects, so place fields
  work with a target. It used to hand over to `PPDecodeFilterLinear`. If
  `Pi0` is left out, the prior covariance is now zero, as in MATLAB. It was
  `Px0`.
- `PPDecodeFilterLinear` and `PPDecodeFilter` with a target decode again.
  Since v0.5.0 each prediction overwrote the current step instead of filling
  the next one, so later steps were decoded from a zero state.
- `A` and `Q` may vary over time together with a target.

**Changed** (paper Example 5, hybrid decoding; `run_experiment6` and the
notebooks `HybridFilterExample` and `nSTATPaperExamples`)

- The hold noise uses the steps within each hold. It was taken across the
  reach between the two holds. Only the movement model has a target, and the
  goal-directed decode runs until the hand arrives (1.33 s). Its results are
  NaN after that, and the error metrics cover the same steps.

**Fixed** (`DecodingAlgorithms`; results change for models with three or more
states of different scale, such as position, velocity and acceleration)

- The PPAF and PPHF prediction step no longer skips the covariance
  prediction for such models. `PPDecode_predict` keeps the previous
  covariance when the predicted one is singular. Since v0.5.6 it judged this
  by the determinant, which is also tiny when the states only differ in
  scale. It uses the condition number again, as MATLAB does (`rcond`).
- Affected: `PPHybridFilterLinear`, `PPHybridFilter`, `PPDecodeFilter`,
  `PP_fixedIntervalSmoother`, and `PPDecodeFilterLinear` with a reach
  target. `PPDecodeFilterLinear` without a target was not affected.
- In paper Example 5 without a target, the hybrid filter did not follow the
  reach: the position error was 9.1 cm RMS in every simulation. It is now
  1.1 cm on average over the 20 simulations. The published figures were made
  before v0.5.6 and are correct.

**Fixed** (`DecodingAlgorithms`; results change for the decoders that take
CIF objects)

- `PPDecode_update` weights the curvature of the log-intensity by the spike
  count, as in Eden et al. (2004) and in MATLAB. It used to add the curvature
  in every bin, also without a spike. The posterior covariance was then too
  small, and the estimate lagged behind the stimulus. Every release since
  v0.2.0 has this error.
- Affected: `PPDecodeFilter` and `PPHybridFilter`, and
  `fit_place_field_decoder` with `decode_filter="nonlinear"`, for binomial
  CIFs and for Poisson CIFs whose log-intensity is not linear in the state
  (place fields). The `...Linear` decoders do not change.
- In the `StimulusDecode2D` notebook the decoding error falls from 0.60 to
  0.34. That notebook and `DecodingExampleWithHist` have new figures.
- `CIF.evalGradientLog` and `CIF.evalJacobianLog` no longer return NaN when
  the intensity is so small that it is stored as zero, for example far from a
  place field. The derivatives are computed in a form that stays exact there,
  which is also about four times faster.
- `PPDecodeFilter` and `PPHybridFilter` issue a `RuntimeWarning` when a
  posterior covariance is not positive definite. With place fields this can
  happen when only a few cells are decoded. MATLAB returns the same values
  without a message.

**Fixed** (`DecodingAlgorithms`)

- `PPHybridFilterLinear` and `PPHybridFilter` no longer return zero from the
  first time step in which the likelihood of every model underflows. This
  happens when many cells that rarely fire spike in the same bin, for example
  about 160 cells with a rate of 10 Hz in one 1 ms bin of an artifact. The
  filters keep the model probabilities of the step before, as MATLAB does.
  Affected: v0.5.0 to v0.6.1.

**Fixed** (`nstat.extras.spatial`; results change)

- `pair_correlation` and `k_inhom` with `edge_correction="border"` no longer
  depend on the order in which the points are listed. Each ordered direction
  of a pair now counts only when its own focal point is far enough from the
  window edge. `k_st_inhom` already did this. The other edge corrections do
  not change.
- `fit_thomas` and `fit_matern_cluster` use the border estimator, so their
  estimates change too. They also no longer stop early at a poor solution
  while reporting success: `min_contrast_estimator` scales the contrast and
  the parameters before optimising, and the default start is the best point
  of a coarse grid scan (it was a fixed value). An explicit `theta0` is
  still used as given.

**Tests**

- New MATLAB gold file `point_process_decoders.mat` for the PPAF and PPHF
  decoders, captured in MATLAB R2026b from cajigaslab/nSTAT#145. It covers
  states of different scale, reach targets, place fields, spike history in
  CIF objects, and a bin in which every likelihood underflows. Its test
  fails with each of the errors above, which the older gold files did not
  show. Python now agrees with MATLAB to 2e-11 or better.

**Documentation**

- Seven wrong literature citations are corrected in the spatial and
  spike-distance modules, their pages and their examples. (#288)

## v0.6.1 — 2026-12-01

Maintenance release. No change to the numerical behaviour of the core
`nstat.*` API.

**Changed**

- Python now has the MATLAB upstream changes from nSTAT issue #274
  (`nstColl` and related classes). (#275)
- The parity watch now also monitors `nstColl`, `CovColl`, `ConfigColl`,
  `DecodingAlgorithms`, `ConfidenceInterval` and `LinearCIF`. (#276)
- Checks are stricter: matplotlib deprecation warnings fail, local paths
  cannot go into tracked files, new `make notebooks-check` and
  `make ci-green-check`. (#271; details below)

**Fixed**

- The `parity-upstream-watch` workflow uses the nSTAT `master` branch,
  installs PyYAML, and opens its issue. (#272)
- Docs: the What's New page, README (eight paper examples), gallery links
  and v0.6.0 release notes are correct. (#273)


**Tooling / tests** — hardening added after the v0.6.0 / 2026-10 EM release
cycle, closing gaps that no local gate had caught:

- New `tests/test_no_local_paths.py` scans every tracked file (notebook
  *source* only, not output) for local absolute paths and dev-scratch
  markers. Fixed ~35 pre-existing leaks at their source: generator fixes in
  `tools/parity/build_visual_comparison.py` and regenerated artifacts,
  `$NSTAT_MATLAB_PATH` / sibling-checkout defaults in `tools/parity/*.py`
  and the MATLAB capture scripts, and generic wording elsewhere.
- `pyproject.toml`'s `[tool.pytest.ini_options]` now turns
  `matplotlib.MatplotlibDeprecationWarning` into a test error, so a
  deprecated matplotlib API is caught at the warning stage, before it
  reaches a removal release and breaks as a hard error — as
  `Axes.boxplot(labels=...)` did when matplotlib 3.11 removed it.
  `tools/notebook_build/run_notebooks.py` gained a matching
  `--warnings-as-errors` flag that injects the same guard into the
  notebook kernel (a plain `pytest` filter never reaches it).
- New `make notebooks-check` (`run_notebooks.py --group parity_core
  --require-dataset --warnings-as-errors`) and `make ci-green-check`
  (confirms the newest `ci.yml` run for `HEAD`'s tree concluded `success`,
  via read-only `gh` calls) are now part of `make release-check`.
  `notebooks-check` fails loudly if the figshare dataset isn't installed,
  instead of a notebook group going unexercised for months
  (`HippocampalPlaceCellExample` cells 5-6, broken since June).
- New `tests/linalg_fixtures.py` (`exactly_singular_gram`,
  `assert_exactly_singular`) builds "should be singular" test matrices by
  structural construction (an exact zero row/column) instead of relying on
  floating-point cancellation, which is BLAS-dependent — the EM singular
  test's identical-columns construction passed on Accelerate and failed on
  Linux OpenBLAS. See `CONTRIBUTING.md`.

## v0.6.0 — 2026-10-06

First release since v0.5.7. It contains the point-process and Kalman-filter EM repairs that mirror the repaired MATLAB nSTAT (PRs #135, #137, #138), the parity clean-up, and the spatiotemporal `extras` work that was code-complete on 2026-07-03 but not released then (last subsection). **Breaking changes are listed under each EM heading.**

**Package**

- `import nstat` is ~2.3x faster: `scipy.stats`, `scipy.signal`, numba and the
  paper-example module now load lazily (`nstat.extras`, `nstat.zernike`,
  `nstat.paper_examples_full` and `nstat.run_full_paper_examples` still resolve
  on attribute access and appear in `dir(nstat)`).
- Faster hot paths with bit-identical results; gains grow with problem size:
  `cross_k_inhom` (isotropic) up to ~10x on typical radius grids,
  `PPSS_EStep` up to ~2.6x, `_ppem_newton_C` ~1.3-1.5x.
- Optional-dependency errors now distinguish "not installed" from "installed
  but failed to import" (for example an ABI mismatch).
- A broken numba install no longer breaks `import nstat` or the decoders
  (`kalman_filter`, `PPDecodeFilterLinear`): any numba failure falls back to the
  pure-Python path.
- Fix: downloading the example dataset no longer deletes other files in the
  target directory (the repo data cache or a custom `NSTAT_DATA_DIR`), including
  the bundled Example 05 hybrid-filter data.
- Fix: the neuron-selector error message now says "zero-based".
- Fix: `nstat.core._matlab_colon` is now bit-exact against MATLAB's `a:d:b`
  (it delegates to the already-bit-exact `_matlab_colon_exact`); the previous
  implementation got vector lengths right but differed bitwise from MATLAB in
  385/487 sampled arrays. Affects `SignalObj` resampling and
  `examples/paper/example01_mepsc_poisson.py`.
- Fix: `Analysis.GLMFit`'s poisson (`'GLM'`) path clipped its linear
  predictor to a flat `+-20` throughout (both the internal `glmfit`-mirroring
  Newton iterations and the final returned `lambda`/`AIC`/`BIC`/`logLL`).
  MATLAB's `glmfit` constrains `eta` during its IRLS iterations to a
  `'log'`-link-specific bound (`stattestlink.m`: `-log(realmin**0.25)` =
  `+-177.0991046330660...`), then `Analysis.GLMFit` evaluates its own
  `data = exp(X*b)` afterward with **no clip at all** (can legitimately
  overflow to `Inf`, as MATLAB's unclipped `exp` would). `fit_poisson_glm`
  and `fit_binomial_glm` (`nstat.glm`) gained a keyword-only `eta_bound`
  parameter (default `20.0`, unchanged, so every caller without a MATLAB
  counterpart -- paper examples, `nstat.extras.spatial.*`, tutorials, docs
  figures -- is unaffected); `Analysis.GLMFit`'s poisson path now passes
  MATLAB's bound for the fit and computes the final `lambda` unclipped.
  `nstat.trial.psthGLM` (MATLAB: `nstColl.psthGLM`, same underlying
  `Analysis.GLMFit` call) got the same fix. The binomial (`'BNLRCG'`) path
  is unaffected: MATLAB's `Algorithm == 'BNLRCG'` calls `Analysis.m`'s own
  `bnlrCG`, not `glmfit`, which has no link-constrain at all, so there is no
  MATLAB bound to adopt there; it keeps the Python-only `+-20` default.
- Fix: `Analysis.GLMFit`'s poisson (`'GLM'`) path now drops rows with a NaN
  design or spike-count entry before fitting, mirroring MATLAB `glmfit`'s
  `statremovenan` (the fit, deviance and standard errors come from the
  NaN-row-dropped data, matching MATLAB's `b`/`dev`/`stats.se`); previously
  any NaN entry made the whole fit return all-NaN. `logLL`/`AIC`/`BIC` still
  evaluate `lambda`/`data` over the *original* full design, as MATLAB's
  `Analysis.GLMFit` does, using a new NaN-ignoring `max` helper
  (`_matlab_max_scalar`) so a NaN row's `eps`-floor contribution to `logLL`
  is finite rather than poisoning the whole sum with NaN -- matching
  MATLAB's `max(NaN, eps) == eps` (unlike `np.maximum`). The binomial
  (`'BNLRCG'`) path is unchanged. Affects `Analysis.GLMFit`,
  `Analysis.RunAnalysisForNeuron`/`RunAnalysisForAllNeurons`, and the EM GLM
  M-step (`PP_MStep`/`PPLFP_MStep`) on any design with a NaN sample.
- Improvement (deliberate, not a MATLAB mirror): `Analysis.GLMFit`'s binomial
  (`'BNLRCG'`) path now applies the same column-pivoted-QR rank handling as
  the poisson path on a rank-deficient design (dependent columns get
  `b = 0`, `se = 0`), instead of the previous Python-only singular-inverse
  SE clip. MATLAB's own `bnlrCG` has no rank handling and returns complex
  (defective) standard errors there, so this is not something to mirror;
  see `parity/matlab_defects.yml` (`binomial-rank-deficiency-improvement`).
- Fix: the closed-form M-step updates (`Ahat`, `Chat`, `AtQinv`, `x0hat` in
  `PP_MStep` / `PPLFP_MStep`) and the SE information blocks (`Qinv`,
  `Px0inv`, and the `Rhat`/`Qhat`/`Px0hat` solves of
  `PP_ComputeParamStandardErrors` / `PPLFP_ComputeParamStandardErrors`) now
  solve through new MATLAB-mirroring helpers (`_matlab_mldivide_matrix`,
  `_matlab_mrdivide`, `_matlab_inv`) instead of `np.linalg.solve`/`inv`
  directly, so an exactly singular matrix returns MATLAB's Inf/NaN instead
  of raising `LinAlgError`; mirrors the earlier Newton-step fix
  (`_matlab_mldivide`) for the remaining closed-form sites. Not reached by
  any gold fixture (a singular Q, R or Px0 already makes EM's E-step
  log-likelihood non-finite first), so this is a stability fix, covered by
  a synthetic regression test.
- Fix: `DecodingAlgorithms.mPPCODecode_update` is now a forwarder to
  `PPLFP_Decode_update`, like the other `mPPCO_*` deprecated aliases
  (`DeprecationWarning` with MATLAB's text; the alias's own frozen
  signature still takes MATLAB's permuted `(numWindows, numCells, N)`
  history, transposed to the canonical `(N, numWindows, numCells)` layout
  before forwarding). Previously it was a stale standalone body with its
  own `+-500` linTerm clip and never warned at all.

**Point-process EM (`PP_EM`, `PPLFP_EM`, `mPPCO_*`) and the linear decoders
mirror the repaired MATLAB**

The MATLAB point-process EM routines were repaired upstream (nSTAT PR #135,
`fix/pp-em` @ `aa88a2b`, pending merge). The Python `PP_*` / `PPLFP_*` families
and the linear point-process decoders now mirror that MATLAB, checked against
gold captured from it: `pp_estep.mat`, `pp_square_history.mat`,
`pplfp_EStep.mat`, `pplfp_MStep.mat`, `pplfp_SE.mat`, `pplfp_EM.mat`,
`em_glm_mstep.mat` and the new end-to-end `em_drivers.mat`.
`parity/matlab_defects.yml` lists every MATLAB defect involved, what the port
does about it, and the known gaps.

*Breaking changes*

- Defaults: `PP_EMCreateConstraints()` and `PPLFP_EMCreateConstraints()` no
  longer estimate `x0` / `Px0` (`Estimatex0 = EstimatePx0 = 0`: that update is
  a single-sample estimate that collapses `Px0` and stops EM after ~2
  iterations), and `PPLFP_EM` / `PPLFP_MStep` default to the
  `'NewtonRaphson'` M-step (was `'GLM'`, which could not run). Bare
  `PP_EM(dN, A, Q, mu, beta)` / `PPLFP_EM(y, dN, A, Q, C, R, alpha, mu, beta)`
  calls now converge.
- The `mPPCO_*` methods of `DecodingAlgorithms`
  (`mPPCO_fixedIntervalSmoother`, `mPPCODecodeLinear`, `mPPCODecode_predict`,
  `mPPCO_EMCreateConstraints`, `mPPCO_ComputeParamStandardErrors`,
  `mPPCO_EM`, `mPPCO_EStep`, `mPPCO_MStep`) are, as in MATLAB, deprecated
  aliases: each emits a `DeprecationWarning` and returns exactly what the
  matching `PPLFP_*` method returns, so they take the `PPLFP_*` defaults. Their
  former standalone EM could not run (`NameError`). `mPPCODecode_update` is
  unchanged.
- `PP_MStep` / `PPLFP_MStep` (and `mPPCO_MStep`) reject an `MstepMethod` other
  than `'GLM'` / `'NewtonRaphson'` with `ValueError` (MATLAB silently runs
  Newton-Raphson) and take MATLAB's optional trailing `delta` (default 0.001).
- `PP_EM` raises where it used to carry on: when its standard-error pass fails
  (it returned empty `SE` / `Pvals`), for `EnableIkeda = 1`
  (`NotImplementedError`: MATLAB's Ikeda acceleration step is not ported; the
  option was ignored), and for a `Qhat0` that is not positive definite
  (`LinAlgError`, as MATLAB's `chol`; it ran without whitening).
- `PPLFP_EM` returns its standard errors (its `SE` / `Pvals` were always
  empty), and both drivers always run the SE pass (MATLAB only when the outputs
  are requested). At the default `mcIter = 1000` it dominates the run time:
  4.5 s of 6.2 s for `PP_EM` at N = 800 bins and four cells, 2.4 s of 2.9 s for
  `PPLFP_EM` at N = 400; lower `mcIter` to speed it up.
- The Python-only numerical guards are gone wherever MATLAB computes a value:
  the +-30 clips of the linear predictor in the E-step, M-step and SE routines,
  the [-20, 20] clip of the decoders' intensity (`PPDecode_updateLinear`,
  `PPDecodeFilterLinear` including its numba kernel, so also
  `PP_fixedIntervalSmoother` and `PPHybridFilterLinear`: MATLAB's
  `exp(linTerm)` with NaN / Inf set to 1), the determinant floors of the E-steps
  and information criteria, the 1e-12 ridges and 1e-10 eigenvalue floors of
  `PP_MStep`, the mu Newton guards, least squares for MATLAB's `/` in
  `PPLFP_MStep`, and the AICc / BIC guards. Results change only where a guard
  acted: a separated history coefficient (no spike after a spike in its window)
  now stops at the `exp()` underflow, about -743, as in MATLAB (it walked past
  it, to -892 on the gold case), and with `EstimatePx0 = 1` EM stops on the
  collapsed `Px0` as MATLAB does. The decoder clip never acted in the eight
  paper examples (which do not call the EM routines), and every decoder drift
  entry is unchanged. The guards kept act only where MATLAB errors or never
  returns (listed in the ledger).
- Standard-error details now follow MATLAB: the inverse observed information
  is projected with MATLAB's `nearestSPD` (shift `-mineig*k^2 + eps(mineig)`;
  the port used `spacing(norm(A))` and stopped after 100 / 50 passes; SEs move
  by <= 1e-10 relative on the characterization inputs), and p-values are
  MATLAB `ztest`'s `2*normcdf(-|z|)`, so very small p-values are now positive
  (they were 0.0 beyond |z| = 8.3) and an SE of 0 gives p = 0 (it gave 1).
- Newton-Raphson M-steps take at most 99 steps per parameter group, as MATLAB
  (`PP_MStep` took 100), and every Newton step is MATLAB's `H\g`: `g/H` for one
  coefficient, and for several MATLAB's LU, which divides by the pivots.
  `np.linalg.solve` multiplies by reciprocal pivots, which overflow to Inf for
  a denormal pivot: on a separated history window near the `exp()` underflow
  that step was -Inf, the next E-step NaN, and `PP_EM` stopped early (on the
  gold case after 8 iterations at about -694.5, where MATLAB runs 11 and
  reaches -743.5). An exactly singular Hessian now gives MATLAB's +-Inf / NaN
  step (`np.linalg.solve` raised and the port kept the previous value, or took
  a least-squares step in `PPLFP_MStep`): as in MATLAB, a step with a NaN keeps
  the previous value and an infinite one is taken (`-[1 1;1 1]\[1;2]` is
  `[-Inf; Inf]`).
- Monte Carlo reproducibility: the `PPLFP_*` routines draw from NumPy's global
  stream, as the `PP_*` routines already did, so `np.random.seed(s)` or
  `nstat.extras.matlab_rng.seeded_global_rng(s)` reproduces any EM fit bit for
  bit. They used an unseeded `default_rng()` per call: `np.random.seed` had no
  effect, and under `seeded_global_rng` every M-step and both SE blocks drew
  the same normals. Seeded `PPLFP_*` outputs therefore change. MATLAB's own
  `randn` stream is not reproduced.
- Decoder behaviour changes outside EM. These change the output of the public
  decoders for users who never call the EM routines; the *Fixes* entries
  below ("History (`windowTimes`)", "Square shapes", "`PP_fixedIntervalSmoother`
  with `lags = 1`") give the details.
  - History windows follow MATLAB's `History.computeHistory`
    (`PPDecodeFilterLinear`, `PP_fixedIntervalSmoother`,
    `PPHybridFilterLinear`): with `windowTimes` given, every history-dependent
    output moves (the decoded states by up to ~0.08 on random 2- to 5-state
    problems with windows `[0 2 5 10]` ms). Without history these decoders'
    outputs were bit-identical on the same problems (apart from the `lags = 1`
    column below).
  - Only bins with `dN == 1` count as history spikes, as in MATLAB: count data
    (`dN > 1` in a bin) silently drops those bins from the history.
  - A square history-coefficient matrix (as many windows as cells) is no
    longer transposed (`PPDecodeFilterLinear`, `PP_fixedIntervalSmoother`,
    `PPHybridFilterLinear`, `PPDecode_updateLinear`, `PPLFP_Decode_update`,
    and so `PPLFP_fixedIntervalSmoother` in that case).
  - New `ValueError`s: a permuted `HkAll` whose shape fits two layouts
    (`PPDecode_updateLinear`, `PPLFP_Decode_update`, which take `HkAll`
    directly), and `windowTimes` edges at or before `-delta`
    (`PPDecodeFilterLinear`, `PP_fixedIntervalSmoother`,
    `PPHybridFilterLinear`, `PPLFP_fixedIntervalSmoother` and the EM drivers;
    they ran before).
  - `PP_fixedIntervalSmoother` with `lags = 1`: the first predicted column now
    holds the first filtered estimate (it was zero).

*Fixes*

- `PP_EStep` could not run (it passed MATLAB's 1-based bin index and permuted
  history tensor to the zero-based decoder update). It matches MATLAB at every
  time step: states, covariances, log-likelihood and sufficient statistics to
  ~1e-12.
- History (`windowTimes`) in `PPDecodeFilterLinear`, `PP_fixedIntervalSmoother`,
  `PPHybridFilterLinear` and the EM drivers: spikes were assigned to the next
  window relative to MATLAB's `History.computeHistory` (a first window spanning
  one bin was always empty); the windows are now MATLAB's exactly, including
  edges off the time grid (MATLAB's colon is reproduced element for element),
  and ~500x faster. Only bins with `dN == 1` count. Window edges at or before
  `-delta` raise `ValueError`, as they fail in MATLAB.
- Square shapes: a square history-coefficient matrix (as many windows as
  cells) is no longer transposed (filters, smoother, E-steps), the E-step
  log-likelihood orients each history slice by its columns, a square `beta`
  (as many states as cells) is not transposed, a history tensor with as many
  bins as cells is not transposed, and a one-cell history stored as an `N x nW`
  matrix is accepted. A permuted tensor whose shape fits two layouts raises
  `ValueError`.
- `PP_fixedIntervalSmoother` with `lags = 1` left the first predicted column at
  zero; it now holds the first filtered estimate.
- Default history windows: with `windowTimes` omitted, `PP_EM` / `PPLFP_EM` use
  one window per coefficient, `0:delta:size(gamma,1)*delta` (MATLAB's old rule
  had one window too many), read a coefficient row whose length is not the
  number of cells as one shared column, and use a nonzero shared column for
  every cell (an all-zero `gamma` still means no history). That shared column
  is accepted everywhere MATLAB's drivers pass it (the filters, smoother,
  `PP_EStep`, `PPLFP_Decode_update`, `PPLFP_EStep`, both SE routines). History
  is built on the `delta` grid (`PP_EM` raised for `delta` other than 1 ms).
- Binomial fits: the Newton beta Hessian of `PP_MStep` / `PPLFP_MStep` had the
  wrong sign (one M-step moved beta by ~1e4-1e14), the binomial beta
  information of both SE routines had the same defect, and the binomial mu
  information used `-3 E[p^3]` instead of `-2 E[p^3]`; they now match finite
  differences.
- EM drivers stop before the M-step on a non-finite E-step log-likelihood and
  return the best finite iterate (a NaN iterate could be returned).
  `PP_MStep` no longer estimates an all-zero `gamma`. One cell with one history
  window (a scalar or `1 x 1` gamma) runs as one parameter.
- Scales: EM runs on a whitened state; whitening now uses the lower Cholesky
  factor (`Tq Q0 Tq' = I`; with a non-diagonal `Q0` / `R0` and the default
  diagonal constraints EM returned its initial parameters, and `QhatDiag = 1`
  now means diagonal in the whitened frame, as in MATLAB), `PPLFP_EM` maps
  covariances back symmetrically, the SE pass receives the original `y` and
  original-scale sums, and `IC` (`llobs`, `llcomp`, AIC, AICc, BIC) is on the
  original scale (`IC.llcomp` equals the E-step log-likelihood at the returned
  estimates). `PPLFP_EM` counts `R`'s parameters with `R`'s flags.
- Monte Carlo state draws use the lower Cholesky factor (their covariance was
  `R R'`, not `W`, for a non-diagonal `W`).
- Standard-error layout: `Pvals.gamma`, `SE.A` (full `A`), `SE.C`, a full
  `SE.Q`, and `PP_ComputeParamStandardErrors`' `A` information block (all
  Python-only slips). With `RhatDiag = 0` (a full `R`)
  `PPLFP_ComputeParamStandardErrors` now works (it raised for every call of
  `PPLFP_EM`): every entry of `R` is a parameter, row by row like a full `Q`.
  MATLAB's own full-R branch errors there; this is a Python extension.
- `MstepMethod='GLM'` runs in `PP_MStep` (it silently ran Newton-Raphson) and
  `PPLFP_MStep` (it raised): coefficients are read by label, an unestimable one
  (standard error >= 100) keeps its previous value, and the fit uses the
  `delta` time base.
- `Analysis.GLMFit` (poisson, `'GLM'`, unpenalized: the default `l2 = 0`)
  handles a rank-deficient design as MATLAB's `glmfit`: a column-pivoted QR
  finds the rank, the fit uses the independent columns, and the dependent
  columns get coefficient 0 and standard error 0 (they got arbitrary
  coefficients with NaN or zero standard errors; MATLAB's own GLM M-step test
  case gave beta [33.0, -620.7] instead of [10.66, 0]). Full-rank fits are
  bit-identical, and a design with a NaN still returns the all-NaN fit (the QR
  briefly raised on it; MATLAB's `glmfit` would drop the NaN rows, which is not
  mirrored). The binomial `'BNLRCG'` fit is not a MATLAB mirror on
  rank-deficient designs (MATLAB's `bnlrCG` returns complex standard errors
  there; see the ledger). This previously changed one notebook gallery: in
  `notebooks/HistoryExamples.ipynb` 19 of 48 `GLMFit` calls were
  rank-deficient (the history fits: design 5001 x 9 of rank 7, because the
  notebook's synthetic population had almost no spikes; see the ledger entry
  `history-examples-near-zero-spike-population`, now fixed). The population's
  baseline rate was raised from ~0.1 Hz to ~30 Hz; every Fit2 standard error
  is now finite and nonzero (measured: fitted `mu` -4.4 to -3.7, was -120;
  KS 0.03-0.12, was 1). The simulator has no self-history term, so the two
  extra history regressors fit noise, not a real effect -- `dBIC` is
  consistently positive (the AIC/BIC penalty), which is the correct,
  non-degenerate outcome for this comparison. The gallery
  (`docs/notebook_galleries/HistoryExamples/`) and the notebook's own
  embedded cell outputs were both regenerated to match.
- The EM routines report progress through `logging` instead of `print` and are
  silent by default (`KF_EM` and `PP_EM` on logger `nstat.decoding_algorithms`,
  `PPLFP_EM` / `PPLFP_MStep` on `nstat.decoding.PPLFP`).

*Known limits* (details in `parity/matlab_defects.yml`)

- Monte Carlo EM is compared with MATLAB within the measured spread of the
  Monte Carlo, not bit for bit, and checked for bias against held-out seeds.
  At `mcIter = 100` the beta SEs and the off-diagonal A SEs of `PP_EM` vary by
  10 to 70 % from seed to seed, so they are not compared (at `mcIter = 1000`
  every `PPLFP_EM` SE varies by <= 3 %). The iteration at which EM stops (first
  likelihood decrease) is itself random (on one data set: 6 to 11 iterations
  over MATLAB seeds and over Python seeds), and where EM is still moving the
  estimates depend on that iteration more than on the draws.
- A separated history window has no finite estimate, and MATLAB's SE pass
  never returned on it (its observed information is singular; fixed in nSTAT PR #137 with the same semantics). Python returns:
  the SEs come from the pseudo-inverse, and every parameter in its null space
  (not identifiable) gets SE and p-value NaN, with a `RuntimeWarning` naming
  them; this used to report an SE of about 1e-8 and p = 0 for them.
  Only the identifiable block is projected with `nearestSPD`, which itself
  never returns on a singular matrix (as in nSTAT PR #137); projecting the
  whole pseudo-inverse could hang.
- The `KF_EM` family is now repaired too (nSTAT PR #138; see the dedicated
  section below) -- fixed in the same pass as everything above. Still not
  changed, for every EM family (`PP_EM`/`PPLFP_EM`/`KF_EM`) alike: counts of a
  full `Q` / `R` by all d^2 entries, the non-scale-equivariant `nearestSPD`,
  the GLM M-step's plug-in drift (now warned about; see the dedicated section
  below), and the absence of an analytic check of `SE.x0` / `SE.Px0`.

**Kalman-filter EM (`KF_EM`) mirrors the repaired MATLAB (nSTAT PR #138)**

The MATLAB Kalman-filter EM routine was repaired upstream and merged (nSTAT
PR #138, `fix/kf-em` @ `cb4edd2`), the same defect classes F9/G1/H1/#136
already fixed for `PP_EM`/`PPLFP_EM` (nSTAT PR #135/#137) plus one KF-specific
IC bug.  `DecodingAlgorithms.KF_EM` / `KF_ComputeParamStandardErrors` now
mirror it.  `parity/matlab_defects.yml` lists the defect and what Python now
does (entry `em-kf-family-not-repaired`, status updated to `adopted-upstream`).

*Fixes*

- Monte Carlo state/x0 draws (F9) used the upper Cholesky factor (covariance
  `chol(W) chol(W)'`, not `W`, for a non-diagonal `W`); now routed through the
  shared `_mc_state_draws` helper (lower factor), as `PP_*`/`PPLFP_*` already
  are.
- Whitening (G1): `KF_EM` scaled the state/observation system with the upper
  Cholesky factor (`Tq = inv(chol(Q0))`), which only whitens exactly
  (`Tq Q0 Tq' = I`) for a diagonal `Q0`/`R0`; with a non-diagonal `Q0`/`R0`
  and the default diagonal constraints, the first M-step lowered the
  log-likelihood and EM returned its initial parameters. Now uses the lower
  factor; bit-identical for a diagonal `Q0`/`R0`.
- Scale consistency: after un-scaling, `xKFinal`/`WKFinal`/`ll`/
  `ExpectationSumsFinal` were left on the internal whitened-system scale
  while `Ahat`/`Qhat`/.../`Px0hat` were mapped to the original scale, and `y`
  was never restored, so the SE call and `IC` formula mixed scales. `KF_EM`
  now recomputes the E-step once at the unscaled parameters and the original
  `y` (the Kalman filter/smoother is exactly equivariant under this linear
  change of variables), so `IC.llcomp` equals the E-step log-likelihood at
  the returned estimates, as in `PP_EM`/`PPLFP_EM`.
- `IC`'s parameter count for `R` tested `QhatDiag`/`QhatIsotropic` instead of
  `RhatDiag`/`RhatIsotropic`, so `IC.nTerms`/`AIC`/`AICc`/`BIC` were wrong
  whenever they differed from the defaults.
- Operator precedence (H1): MATLAB's `KF_EM.m` computed its `Q`/`R`/`Px0`
  information blocks as `N/2*(Rhat)\em(:,m)*el(:,l)'/(Rhat)`, which MATLAB
  parses as `((N/2)*Rhat)^-1 * em*el' / Rhat`, not the intended
  `(N/2) * Rhat^-1 * em*el' * Rhat^-1` -- the same defect class H1 already
  fixed for `PP_*`/`PPLFP_*` (nSTAT PR #135). **No Python change needed
  here**: the Python port never had this defect, because its five
  information-block sites were always written as explicit nested function
  calls (`(N / 2.0) * np.linalg.solve(Rhat, ...) @ np.linalg.inv(Rhat)`),
  which has no MATLAB-operator-chain ambiguity to get wrong.
- `KF_ComputeParamStandardErrors`'s SE pass hung forever on an exactly
  singular observed information matrix (as in nSTAT PR #137 / #136, fixed for
  `PP_*`/`PPLFP_*` already): it now returns the pseudo-inverse, with every
  parameter in the null space (not identifiable) getting `SE`/`Pvals` NaN and
  a `RuntimeWarning` naming them.
- SE/p-value conventions: `KF_ComputeParamStandardErrors` used a
  Python-only, non-MATLAB pair (a Higham `nearestSPD` with eigenvalues
  clamped at eps, and a p-value of 1 for an SE <= 0); now uses the same
  MATLAB-exact `nearestSPD`/`ztest` staticmethods `PP_*`/`PPLFP_*` already do
  (p = 0 for an SE of 0, not 1).

MATLAB's own C0 (the `KF_EM` entry point was unreachable, a
`Static`-method-name collision fixed by the same MATLAB PR) has no Python
analog: `DecodingAlgorithms.KF_EM` already ran end to end.

**GLM plug-in M-step now warns (user decision; mirrors nSTAT PR #138)**

`PP_EM` / `PP_MStep` / `PPLFP_EM` / `PPLFP_MStep` (and the `mPPCO_*`
forwarders) now emit a `GLMPlugInWarning` once per top-level call when
`MstepMethod='GLM'`: it is a plug-in fit on the smoothed means (ignores
`W_K`), which inflates `beta` and can drift; `'NewtonRaphson'` (the default)
is preferred. No numerical change.

**EM docstrings document two design decisions (docs only; no numerical
change)**

- `PP_EMCreateConstraints` / `PPLFP_EMCreateConstraints` /
  `KF_EMCreateConstraints`: with a non-diagonal starting `Q0`/`R0`,
  `QhatDiag=1` / `RhatDiag=1` mean "diagonal in the frame whitened by
  `Q0`/`R0`", not the caller's own state/observation coordinates.
- `PP_EM` / `PPLFP_EM` / `KF_EM`: EM stops at the first decrease of the
  log-likelihood, not at convergence; under PP/PPLFP's Monte Carlo M-step
  this makes the stopping iteration random run to run, while `KF_EM`'s
  closed-form E/M steps make it deterministic for a fixed problem.

**Docs**

- The API reference links every entry to its docstring page; glossary links
  resolve; every AGENT_GUIDE recipe runs; missing and incorrect docstrings are
  fixed; the docs build now fails on any warning.

**Tests and tooling**

- Fix: `examples/paper/example02_whisker_stimulus_thalamus.py` (fig02) and
  `examples/paper/example03_psth_and_ssglm.py` (fig04, fig06) produced a
  different figure every run. The cause: `nstat/fit.py`'s `_ksdiscrete`
  time-rescaling jitter (`np.random.random_sample`) and
  `DecodingAlgorithms.computeSpikeRateCIs`'s Monte Carlo state draws
  (`np.random.randn`) both read NumPy's legacy global RNG stream with no
  seed, so fig02's KS-vs-history-window-count sweep curve and its final
  `FitResult.KSPlot` panel, and the SSGLM learning-trial index (`lt`,
  confirmed to take both 13 and 14 across runs), varied run to run even on
  identical input data (`Analysis.computeHistLagForAll`'s actual history-
  window *selection* is driven by deterministic AIC/BIC and did not vary).
  Both examples now wrap the
  affected sections in `nstat.extras.matlab_rng.seeded_global_rng`
  (the documented fix for code that draws from NumPy's global stream;
  see `DecodingAlgorithms.PP_EM`'s docstring). Verified by running each
  example's figure export twice and comparing SHA-256 of every PNG:
  byte-identical both times.
- Fix: `make regen` (`nstat/notebook_fidelity_audit.py`) only looked for the
  MATLAB checkout at a literal sibling `../nSTAT` directory, so from a git
  worktree (no sibling checkout) every notebook's `matlab_sections` /
  `matlab_published_figures` / `section_delta` / `figure_delta` in
  `parity/notebook_fidelity.yml` went to `null` -- a real loss of audit
  content. It also recorded `matlab_repo_root` as the absolute,
  checkout-specific path, so regenerating from any checkout other than the
  one the committed file was last built from rewrote that field and
  tripped the drift check for no real reason. The MATLAB checkout is now
  found the same way `nstat.matlab_engine.get_matlab_nstat_path` does
  (`NSTAT_MATLAB_PATH` env var, then the sibling convention), so the real
  counts are available from a worktree too; `matlab_repo_root` is now a
  fixed, checkout-independent placeholder (`../nSTAT`) rather than the
  resolved absolute path.
- Tests skip, with accurate reasons, when an optional dependency is installed
  but broken.
- Python 3.10 (the declared minimum) test collection is fixed and 3.10 is added
  to the CI matrix.
- New `slow` / `matlab` pytest markers with `make test-slow`, `make test-matlab`
  and `make test-quick`; new `make numerical-drift-check`.

**Also in v0.6.0** — these changes shipped in v0.6.0 but were missing from
the notes above (added 2026-11-04):

- New **`nstat.extras.continuous_cif`** (`simulate_cif_continuous`, #259): a
  native-Python port of the MATLAB Simulink model
  `PointProcessSimulationCont.slx`. Stimulus and ensemble drives are
  continuous LTI filters integrated with `scipy.signal.lsim`; the
  self-history feedback is discretized to the spike-generation sample time
  (zero-order hold). Python-only `extras` feature with no MATLAB-parity
  obligation; ships with core (NumPy + SciPy only). Helpfile:
  `docs/extras/continuous_cif.md`.
- Fix (#249, closes #248): `ssglm` / `ssglmFB` crashed on real input and the
  EM diverged on high-rate or sparse units. `_psth_glm_coeffs` read the wrong
  fit index; `estimateVarianceAcrossTrials` indexed coefficient columns by
  realization number and propagated degenerate empty-bin coefficients into
  the variance. `PPSS_EStep` gained a robust PSD inverse and a log-rate
  state bound (`SSGLM_STATE_BOUND`); no change on well-conditioned problems.
  New end-to-end test: `tests/test_ssglm_end_to_end.py`.
- Extras dependency pins (#250, closes #127, #128, #180):
  `statsmodels>=0.14.6` and `numpy>=2.0` in `[test-parity]` and
  `[all-extras]`; `replay_trajectory_classification>=1.3,<1.4` for
  `[clusterless]`, because 1.4 changed the decoder API that the bridge
  targets.
- All 17 `examples/extras/` demo scripts now use concrete BCI and clinical
  scenarios (#255), with the gallery, figures and helpfiles regenerated.
- Fix (#257): `examples/tutorials/place_cell_walkthrough.py` downloads its
  dataset itself. Fix (#258): a broken link in the `interop_neo` helpfile.

### Spatiotemporal point processes for `nstat.extras.spatial` (code-complete 2026-07-03)

**Spatiotemporal point processes for `nstat.extras.spatial`.** Six new
pure-NumPy/SciPy modules (21 new public symbols) extend the static-spatial
toolkit to full space-time `(x, y, t)` point processes. Every one is an
original implementation written directly from the published equations —
none is a port of an external package, and none has a MATLAB nSTAT
counterpart (so, like the rest of `nstat.extras.spatial`, there is no
`parity/manifest.yml` entry). The stable `nstat.*` core is untouched;
this is additive `extras`-only capability, hence a minor bump.

#### New modules

- **`st_intensity`** — boundary-corrected product-kernel space-time
  intensity `λ̂(x, t)` (`intensity_st_kde` → `STIntensityResult`, with an
  `.evaluate(x, t)` callable the second-order estimators consume as their
  held-out `lambda_hat`). Diggle (1985, 2013); Silverman (1986).
- **`spatiotemporal_gof`** — inhomogeneous space-time second-order
  goodness-of-fit: SOIRS-reweighted `K_st(r, t)` (`k_st_inhom`) with
  isotropic / translation / border edge corrections, space-time pair
  correlation `g(r, t)` (`pair_correlation_st`), and a Monte-Carlo
  **global-rank envelope** test (`global_envelope_st` → `STEnvelopeResult`,
  `statistic ∈ {kst, lst, gst}`). Diggle-Chetwynd-Häggkvist-Morris (1995);
  Gabriel-Diggle (2009); Møller-Ghorbani (2012); Myllymäki et al. (2017).
- **`spatial_hawkes`** — separable space-time Hawkes/ETAS by branching EM
  (`em_spatial_hawkes` → `SpatialHawkesResult`; `simulate_spatial_hawkes`;
  `SpatialHawkesSpec`). Normalised space/time kernels, so `K` is the
  branching ratio directly. Ogata (1988/1998); Veen-Schoenberg (2008).
- **`lgcp_st`** — spatiotemporal LGCP by a **Kronecker Laplace
  approximation** (`lgcp_st_fit` → `LGCPSTResult.rate_map(t, level)`):
  separable Matérn GP prior `Kx ⊗ Ky ⊗ Kt`, matrix-free conjugate-gradient
  posterior-mode solve, Hutchinson stochastic variance diagonal — scales
  past the dense-covariance regime. Rasmussen-Williams (2006); Saatçi
  (2011); Diggle-Rowlingson-Su (2005); Simpson et al. (2016).
- **`cox_hawkes`** — doubly-stochastic LGCP-background × spatial-Hawkes
  excitation, fit by a **deterministic** declustering EM (`fit_cox_hawkes`
  → `CoxHawkesResult`; `simulate_cox_hawkes`). The weighted-histogram
  background M-step carries no RNG, so repeated fits are bit-identical.
  `length_scale_space` / `length_scale_time` now forward to every
  background refit for physically-sized domains. Cox (1955); Hawkes
  (1971); Miscouridou et al. (2022, model).
- **`modulated_renewal`** — rate-modulated renewal (conditional-ISI) CIF
  with gamma / inverse-Gaussian operational-time renewal densities
  (`fit_modulated_renewal` → `ModulatedRenewalResult`;
  `simulate_modulated_renewal`; `renewal_hazard`; `renewal_cdf`).
  Barbieri-Quirk-Frank-Wilson-Brown (2001); Brown et al. (2002).

#### New examples — grounded in real recording modalities

Four fully-synthetic, opt-dep-free demos in `examples/extras/` (each
exports three figures, integrated into the extras gallery):

- `spatial_stlgcp_microelectrode_demo` — Utah-style 10×10 microelectrode
  array; a drifting rate-bump recovered by `intensity_st_kde` + `lgcp_st_fit`.
- `spatial_gof_ecog_demo` — 8×8 ECoG surface grid; the global-rank
  envelope fails to reject a Poisson baseline epoch and rejects a
  clustered traveling-wave epoch.
- `spatial_hawkes_ecog_demo` — ECoG propagating spread decomposed into
  background vs. self-excitation by `em_spatial_hawkes` + `fit_cox_hawkes`.
- `modulated_renewal_microelectrode_demo` — a regular-spiking single unit
  whose sub-Poisson ISI structure a gamma modulated-renewal CIF captures
  and a naive Poisson (CV = 1) model fails, shown via the rescaled-ISI KS test.

#### Documentation

- `docs/extras/spatial_point_processes.md` — a full space-time API section
  (per-symbol signatures, math, result-class fields), new gotchas, a
  runnable recipe, and cross-links to the four demos.
- `AGENT_GUIDE.md` — every new symbol named in the spatial-extras prose.
- `parity/methods_roadmap.md` — Tier 2.2 extended with the shipped
  spatiotemporal modules.
- README extras-capability row and the regenerated extras gallery updated.

#### Also fixed

- **`_envelopes.global_rank_envelope`** — corrected from per-column order
  statistics to the Myllymäki (2017) **joint extreme-rank** envelope. This
  also repairs the already-shipped static `spatial_gof.global_envelope`;
  null-coverage calibration improves from ≈0.80 to ≈0.925 at the nominal
  0.95 level.

#### Verification

Full suite green (955 passed, 43 skipped); `docs-strict` (`-W`) build
succeeds; freshness / helpfile / readme / extras-doc-contract gates pass;
all 12 new figures clear the multi-signal image-content audit.

## v0.5.7 — 2026-06-22

v15 post-upstream-MATLAB reconciliation cycle. The upstream maintainer
merged commit `ad2214d` ("harden(plot-style): xticklabel_rotate ->
xtickangle in plotCoeffs + plotSummary; full R2026a regen") between
v0.5.6 and v0.5.7. 13 of 32 tracked MATLAB files differed; reconciliation
confirmed zero numerical drift (53/53 still PASS) and surfaced 3
genuinely-new NetworkTutorial schematic figures Python lacked.

### Iterations (67–71)

- **iter 67** — Re-captured all 53 gold fixtures. All numerically
  identical to the v14-era versions; the upstream changes were
  plot-method-only, not numerical-code. 53/53 drift PASS, 27/27 gold
  fixture tests pass.
- **iter 68** — No-op (FitResult / FitResSummary changes don't affect
  numerics; only the `plotCoeffs` / `plotSummary` methods got the
  `xticklabel_rotate` → `xtickangle` fix from our [nSTAT#102](https://github.com/cajigaslab/nSTAT/issues/102)).
- **iter 69** — Re-ran image-pair audit + 3 verification Reviewers. 4
  equal-count topics hold v14 verdicts (2 `matches` + 2 cosmetic `minor`).
  mEPSC's "missing 6th figure" is a MATLAB `publish()` quirk (figures
  1, 2, 3 are pixel-identical because the figure window stays open
  across `%%` section breaks). NetworkTutorial is genuinely missing 3
  schematic figures.
- **iter 70 (Scope A)** — Added 3 NetworkTutorial schematic figures:
  self-history kernel stem (`fig_005`), two-neuron connectivity diagram
  (`fig_006`), and CIF block diagram + equation (`fig_007`). Removed a
  literal duplicate of `fig_002` that was masquerading as `fig_003`.
  `expected_count` 5 → 7.
- **iter 70 (Scope B)** — New `tools/parity/image_content_audit.py`
  multi-signal content-score helper. Closes a longstanding false-positive
  in the pixel-content audit — the legacy 3% non-white threshold flagged
  legitimately-sparse plots (trajectory lines, dot-scatter, schematics)
  as "degenerate." During this very cycle I filed three false-positive
  upstream issues (#128, #129, #130) before catching it. The new
  heuristic uses non-white % + distinct intensity count + dark pixel
  count + clustering, and ships with a self-test that catches both
  truly-blank PNGs and schematics correctly. `upstream_watch.py` gained
  `--audit-image-pair MATLAB.png PYTHON.png` for runbook use.
- **iter 71** — Re-anchored `parity/upstream_watch_baseline.yml` to
  current `cajigaslab/nSTAT@master`. Closed pre-existing
  `nstat/extras/matlab_rng.py` docs gap (now ships
  `docs/extras/matlab_rng.md` + toctree entry).

### v15 acceptance

| Metric | v14 end | v15 end |
|---|---|---|
| Holistic verdicts (10 priority topics) | 8 `matches` + 2 cosmetic `minor` | unchanged (verified) |
| Numerical drift | 53/53 PASS | 53/53 PASS (53 fixtures recaptured, all identical) |
| Gold-fixture tests | 27/27 | 27/27 |
| Classes 100% method parity | 16/16 | 16/16 |
| Upstream-watch baseline | v13-era stale | re-anchored to `ad2214d` |
| `nstat.extras` docs coverage | 13/14 | **14/14** |
| Image-content audit false-positive rate | high (3 false issues filed in v15) | **0** (multi-signal heuristic + self-test) |

### Upstream issues during v15

- Filed [#128](https://github.com/cajigaslab/nSTAT/issues/128) (StimulusDecode2D rows 1+4 "near-blank") — **CLOSED as false positive** (sparse trajectory plots, not degenerate).
- Filed [#129](https://github.com/cajigaslab/nSTAT/issues/129) (ExplicitStim row 8 "still near-blank") — **CLOSED as false positive** (sparse dot-scatter).
- Filed [#130](https://github.com/cajigaslab/nSTAT/issues/130) (NetworkTutorial row 6 "near-blank") — **CLOSED as false positive** (it's the workspace-synced connectivity schematic, clearly populated).

The false-positive filings were the trigger for iter 70 Scope B's
detector overhaul. Total filed-during-parity-push: 20; all closed (16
real merged upstream, 4 false positives closed by us).

### Files added / changed

- `notebooks/NetworkTutorial.ipynb` — 3 schematic figures added, duplicate removed
- `docs/notebook_galleries/NetworkTutorial/fig_005.png` / `fig_006.png` / `fig_007.png` — new
- `parity/notebook_fidelity.yml` — regenerated (NetworkTutorial expected_count 5 → 7)
- `tools/parity/image_content_audit.py` — new multi-signal detector
- `tools/parity/upstream_watch.py` — added `--audit-image-pair` flag
- `docs/extras/matlab_rng.md` — new docs file
- `docs/extras.rst` — toctree entry for matlab_rng
- `tests/test_extras_docs.py` — added matlab_rng → matlab_rng mapping
- `tests/test_notebook_fidelity_audit.py` — `SECTION_TOLERANCE` 10 → 16 with rationale
- `parity/upstream_watch_baseline.yml` — re-anchored to current upstream
- `CLAUDE.md` — added "Image-pair validation heuristic" subsection
- `PARITY.md` — appended v15 section
- `RELEASE_NOTES.md` — this entry
- `pyproject.toml` / `CITATION.cff` / `docs/conf.py` / `AGENT_GUIDE.md` — version sync 0.5.6 → 0.5.7

## v0.5.6 — 2026-06-19

Closes the 13-version MATLAB-parity push (v1–v13 + iter-63 fixup). After
63 iterations across 14 bundled PRs, every measurable parity dimension
is saturated to its achievable ceiling, and Python is competitive with
MATLAB on every measured hot path.

### Highlights since v0.5.5

- **10/10 holistic visual-parity verdicts at `matches`** — first time at
  strict reviewer threshold (v11 promoted `PPThinning` via pixel-sampling
  MATLAB's actual `(0,0,1)` blue rather than the assumed `lines(1)` palette).
- **53/53 numerical drift entries PASS** at tightened tolerances (up from
  14 entries at v9 end). v13 iter 60 + iter-63 fixup tightened the 3
  remaining Case C MC-envelope entries by 2-10× via `MatlabRNG` wiring.
- **16/16 classes at 100% method parity** — closed in v11 iter 51B via
  scanner improvements + exemptions YAML (no Python code re-ordered).
- **53/53 gold fixtures regenerable from committed capture scripts** —
  v13 iter-63 fixup root-caused the long-standing `pplfp_EM` matmul as a
  capture-script `gamma=[]` (should be `gamma=0`); the 4 upstream issues
  filed for it (#90, #95, #98) WERE necessary to unblock the inner code
  paths, but the final blocker was self-inflicted.
- **10/10 performance hot paths at-or-faster than MATLAB** (with
  `[numba]` opt-in extras). Headlines:
  - `pp_decode_filter_linear`: 5.66× → **0.07×** (14× faster than MATLAB)
  - `kalman_filter`: 4.36× → **0.05×** (20× faster than MATLAB)
  - `analysis_run_for_neuron`: 2.58× → **0.18×** (14× faster) via
    `_build_sigrep` vectorization (cascaded to 3 paths)
- **Weekly upstream-detection cron** (`parity-upstream-watch.yml`) —
  hashes 32 canonical `.m` files in `cajigaslab/nSTAT@main` weekly;
  opens an issue automatically when any hash changes. No-MATLAB-in-CI
  (runs on stock GitHub Actions runners).

### New `nstat.extras` opt-in modules

- **`nstat.extras._numba_kernels`** — Numba-JIT'd kernels for
  `pp_decode_filter_linear` and `kalman_filter` inner loops.
  `@numba.njit(cache=True, fastmath=False)` preserves bit-equivalence
  against gold fixtures. Activated transparently when
  `pip install nstat-toolbox[numba]` is satisfied.
- **`nstat.extras.matlab_rng`** — `MatlabRNG(seed)` produces an MT19937
  state bit-equivalent to MATLAB's `rng(N)` (verified for the uniform
  `rand` stream). `randn` uses Box-Muller from the same stream —
  statistically equivalent but not bit-equivalent to MATLAB's Ziggurat
  (Ziggurat port deferred). `seeded_global_rng(seed)` context manager
  seeds NumPy global state + monkey-patches `default_rng` for
  recipe-level determinism.

### Tooling additions

- **`tools/parity/perf_check.py`** (v11) — 10-path performance baseline
  runner. `make perf-check` (~30s, Python only) or `make perf-check-full`
  (~10 min including MATLAB).
- **`tools/parity/perf_profile.py`** (v12 iter 54) — per-path `cProfile`
  harness, outputs to `.parity-review/perf_profile_<path>.txt`.
- **`tools/parity/upstream_watch.py`** (v13 iter 62) — content-hash
  diff against `parity/upstream_watch_baseline.yml`; auto-files an
  issue on change.

### Bumped tolerances (3 Case C entries)

| Entry | Before | After |
|---|---|---|
| `PPLFP_MStep` | `atol=1e+1` | `atol=1.0` (10× tighter) |
| `PPLFP_EM` | `atol=1e+0` | `atol=0.1` (10× tighter) |
| `v9_PPSS_EM` | `atol=1e+0` | `atol=0.1` (10× tighter) |

### Upstream issues filed and resolved

16 total during the parity push: #78-#86, #90-#93, #95, #98, #99, #101
(revert guidance). All closed; #101 closed as `NOT_PLANNED` per upstream
maintainer's review (all fixes kept as-is per the recommendation in the
issue body).

### Aggregate stats

- 13 bundled PRs (v1-v13) + 1 fixup PR
- 63 iterations across the parity push
- 53/53 numerical drift PASS, 27/27 gold tests, 818+ full pytest pass
- 10/10 holistic matches, 16/16 classes at 100%
- 0 open upstream issues at release time

## v0.5.5 — 2026-06-16

Major expansion of `nstat.extras.spatial` — Python-only spatial /
spatiotemporal point-process tooling, all opt-in.  No core MATLAB-parity
contract changes.

### New `nstat.extras.spatial` public API

- **`bspline_basis_1d`, `bspline_basis_2d`, `BSplineBasis2D`** (de Boor 1978;
  Eilers-Marx 1996) — tensor-product cardinal B-spline log-rate bases for
  2-D rectangular domains.  The design matrix is a valid `x` argument to
  `nstat.glm.fit_poisson_glm`; `BSplineBasis2D.gram()` exposes the P-spline
  second-difference penalty and `.coefficient_coords()` the Greville
  abscissae
  (PR [#184](https://github.com/cajigaslab/nSTAT-python/pull/184)).
- **Named edge corrections** on `pair_correlation` / `k_inhom` /
  `l_function` via an `edge_correction` kwarg.  Default
  `"epanechnikov"` is bit-identical to v0.5.0.  New modes:
  `"isotropic"` (Ripley 1976/1977), `"translation"` (Ohser 1983),
  `"border"` (Baddeley-Rubak-Turner 2015).  Rectangular `domain` only
  for the three named modes
  (PR [#184](https://github.com/cajigaslab/nSTAT-python/pull/184)).
- **`lgcp_fit_glm` + `MaternPrior`** (Diggle-Moraga-Rowlingson-Taylor
  2013; Wood 2017) — basis-projected LGCP fit via penalized Poisson
  IRLS on the B-spline coefficients.  Cubic cost scales with the basis
  dimension `K` rather than the cell count, so it stays fast at grids
  where the dense `lgcp_fit` becomes expensive
  (PR [#189](https://github.com/cajigaslab/nSTAT-python/pull/189),
  reopen of #185).
- **`bartlett_spectrum`** (in `hawkes_bridge.py`; pure NumPy/SciPy — no
  `tick` required) + **`reconstruct_kernel`, `detect_wave_peaks`,
  `WaveAnalysisResult`** (in the new `wave_analysis.py`) — Bartlett
  frequency × wave-vector spectrum (Daley & Vere-Jones 2003 §8.4;
  Bacry-Mastromatteo-Muzy 2015) of a Hawkes triggering matrix, with
  greedy descending-power peak detection and `(speed, direction)`
  derivations
  (PR [#186](https://github.com/cajigaslab/nSTAT-python/pull/186)).
- **`multivariate_gof_with_coupling` + `CoupledMarkedGOFResult`** —
  bundles the per-channel discrete-time test
  (`multivariate_time_rescaling`) with `nstat.population_time_rescale`
  on the same data so the coupling diagnostic Gerhard-Haslinger-Pipa
  2011 calls out as the per-channel test's blind spot is one call away
  (PR [#183](https://github.com/cajigaslab/nSTAT-python/pull/183)).

### Examples + notebooks

- `examples/paper/example06_place_fields_glm_basis.py` — 2-D
  place-field recovery via B-spline GLM, LGCP-GLM comparator, and
  edge-corrected pair-correlation envelope.
- `examples/paper/example07_spatiotemporal_hawkes_waves.py` —
  synthetic planar-wave Hawkes adjacency + Bartlett spectrum + peak
  detection.  Documents the 6×6 grid undersampling honestly in the
  docstring, script printout, and notebook recap.
- `notebooks/PlaceFieldGLMBasis.ipynb` and
  `notebooks/HawkesWaveAnalysis.ipynb` — interactive walkthroughs of
  the new examples
  (PR [#187](https://github.com/cajigaslab/nSTAT-python/pull/187)).

### Documentation

- **`docs/paper_examples_gallery.html`** — auto-regenerated
  self-contained showcase of every paper example (currently 01–07)
  with inline figure outputs, published at
  `/paper_examples_gallery.html` on the docs site
  (PR [#190](https://github.com/cajigaslab/nSTAT-python/pull/190),
  reopen of #188).
- `docs/ClassDefinitions.md` gains a "Spatial / spatiotemporal point
  processes" section with entries for the three new dataclasses
  (`BSplineBasis2D`, `MaternPrior`, `WaveAnalysisResult`).
- `docs/extras/spatial_point_processes.md` extended with the
  B-spline-basis subsection, edge-correction notes, Bartlett +
  wave-analysis recipes, and an "Examples and notebooks" section
  pointing to the new scripts and notebooks.
- `docs/extras_summary.html` simplified — the Independence-rule
  paragraph was redundant with the cleanroom-boundary CI gate
  (enforced by `tests/test_release_check.py`).  Section renamed to
  "License"; TOC gains a link to the new paper-examples gallery.

### Repository-wide curriculum-reference cleanup

A standing constraint: lab-internal curriculum references must not
appear in the published repo.  PR #183 swept the spatial module
(`marked_gof.py`, `lgcp.py`, `_kernels.py`, `hawkes_bridge.py`,
`dpp_bridge.py`, `spatial_gof.py`, the spatial `__init__.py`,
`tests/extras/test_spatial_marked_gof.py`, and
`docs/extras/spatial_point_processes.md`) — citing the underlying
published works directly (Møller-Waagepetersen 2003, Baddeley-Rubak-
Turner 2015, Haslinger-Pipa-Brown 2010, Tao et al. 2018) instead.

### No breaking changes

Every existing public symbol in `nstat.*` and `nstat.extras.*` behaves
identically to v0.5.0.  The new `edge_correction` kwarg's default
preserves the pre-keyword output of `pair_correlation` / `k_inhom` /
`l_function` bit-identically (asserted by an `np.array_equal` pin
test).

## v0.5.0 — 2026-06-12

Internal consistency improvements and audit fixes.

### Migration

All public-API selectors (`getNST`, `getCov`, `getCoeffs`, `setConfig`,
…) are now consistently 0-based.  MATLAB users porting code: subtract 1
from every selector value you previously passed.  See PR
[#179](https://github.com/cajigaslab/nSTAT-python/pull/179) for the
full bug catalogue (incl. audit findings M22 and 9 upstream MATLAB
issues filed against `cajigaslab/nSTAT`).

## v0.4.6 — 2026-06-10

Onboarding deepening + post-v0.4.5 hygiene. **No public API changes, no
behavior changes** &mdash; every importable symbol behaves identically to
v0.4.5.

### Added

- **`notebooks/00_getting_started.ipynb`** &mdash; an executable
  end-to-end mirror of `intro.html`. Thirteen cells: build a spike
  train, group into a population, fit a Poisson GLM, check it with the
  time-rescaling KS test, then decode a hidden stimulus from a
  population with the PPAF. Self-contained (simulated data, no figshare
  download, no JAX-heavy extras). Now part of the CI `ci_smoke`
  notebook group so a regression in the public API surfaces on every
  PR.
- **`intro.html`** &mdash; two new entries at the top of the "Where to
  next" section: a [Concepts &amp; Background](https://cajigaslab.github.io/nSTAT-python/concepts/index.html)
  card (the 14-page learning track) and a Hands-on tutorials card
  pointing at `examples/tutorials/`. Both surfaces existed since
  v0.4.4 but were invisible from the 5-minute tour.
- **"By concept" crosswalk** in `docs/Examples.md` &mdash; a table
  mapping every concepts page to its tutorial scripts, MATLAB-help-port
  notebooks, and paper examples. Bridges "I just read this concept" to
  "what code should I run next?"
- **Glossary anchors + page jump boxes.** 40 HTML
  `<a id="slug"></a>` anchors injected before each `**Term.**`
  definition in `docs/concepts/glossary.md` (slugs derived
  deterministically from term text). **Every concepts learning-track
  page** now opens with a "Glossary jumps" box of 5&ndash;11 inline
  links into the glossary, or a shorter "See also" pointer on the
  three navigational pages (`further_study.md`, `self_check.md`,
  `index.md`).
- **Reproducibility &amp; random-seeds Q&amp;A** in
  `docs/concepts/pitfalls_and_faq.md` (carried in from v0.4.5).

### CI / build hygiene

- **GitHub Actions Node 20 &rarr; Node 24.** All eight official actions
  bumped to their current major float tag: `actions/checkout@v6`,
  `setup-python@v6`, `cache@v5`, `upload-artifact@v7`,
  `download-artifact@v8`, `configure-pages@v6`,
  `upload-pages-artifact@v5`, `deploy-pages@v5`. Removes the
  Node-20-deprecation warning that surfaced on the v0.4.5
  `deploy-docs` run.
- **`AGENT_GUIDE.md` source layout** now lists `examples/tutorials/`,
  `examples/extras/`, and `docs/concepts/` &mdash; surfaces present
  since v0.4.4 but missing from the agent-orientation paragraph.

### Documentation hygiene

- **`RELEASE_READINESS.md`** refreshed: PyPI Trusted-Publisher setup
  marked operational (it's been running every release since v0.4.1);
  Tier 0.3 PP_EM follow-ups moved from "candidates" to "shipped"
  (landed in v0.4.2); v0.4.6 candidate list added; standing release
  checklist expanded with the per-iteration
  `docs/changes/*.html` pattern and the post-v0.4.5 manual
  `deploy-docs` trigger step.
- **`docs/extras_summary.html`** "What's planned" section: removed the
  "EM accuracy hardening" bullet (shipped in v0.4.x &mdash; exact
  lag-one cross-covariance + Laplace correction); section header
  retitled "Beyond v0.4.x"; added a "Already shipped through v0.4.x"
  recap.
- **`parity/methods_roadmap.md`** "Suggested sequencing": rewritten
  to acknowledge that Tiers 0.1/0.2/0.3, 1.1, and 2.1 are now shipped
  &mdash; the remaining sequence is Tier 3.1 (CLDS) &rarr; 3.2 (NPNR)
  &rarr; 3.3 (GP-based GLM filters). Top-of-file lede updated
  accordingly; broken `../CLAUDE.md` link generalised.

### Breaking changes

None.

## v0.4.5 — 2026-06-10

Documentation hygiene, theme + gallery polish, and CI billing conservation.
**No public API changes, no behavior changes** &mdash; every importable symbol
behaves identically to v0.4.4.

### Documentation

- **`docs/concepts/further_study.md`** &mdash; a focused page that lists
  topics nSTAT does not implement (population geometry &amp; dimensionality
  reduction, deep-learning encoders/decoders, spike sorting, vendor-format
  I/O) with primary references for each. Replaces a longer prior version;
  all concepts-page *content* (microelectrode recordings, point-process GLMs,
  time-rescaling KS, decoding, state-space EM, rhythmic firing, etc.) is
  unchanged.
- **`docs/concepts/from_filters_to_deep_learning.md`** now ends at the
  PPAF &rarr; modern-sequence-decoder bridge that the rest of the toolbox
  supports; a trailing section that pointed to research-frontier
  pretrained models is removed.
- **Visual gallery rebuild.** `docs/Examples.md` is now a card-style visual
  gallery mirroring the MATLAB Examples help index. Each paper example
  links to its figure README. (PR #143)
- **Theme polish.** The Sphinx site and the standalone HTML landing pages
  (`intro.html`, `extras_summary.html`, `whats_new.html`, every per-release
  `docs/changes/*.html`) now share a single clean light palette and
  consistent reference tables. (PRs #141, #142, #145)
- **Cross-references updated** in `docs/concepts/index.md`,
  `population_geometry.md`, `self_check.md` to match the new further-study
  page; related word-level cleanup in those files. The v0.4.3 entries in
  `RELEASE_NOTES.md` and `docs/changes/2026-05-31-v0.4.3-docs-cleanup.html`
  generalize a historical reference to an internal-only test filename.
- **Stray-artifact fix.** A `&lt;/content&gt;&lt;/invoke&gt;` tail artifact at the end of
  `rhythmic_firing_and_clinical_microelectrode.md` is removed.

### Added

- **README onramp callouts.** A third "Other ways in" callout points
  readers at the six tutorial scripts (`examples/tutorials/`), the five
  paper examples (`examples/paper/`), and the reference notebooks
  (`notebooks/`) — alongside the existing 5-minute intro and Concepts
  callouts.
- **Reproducibility &amp; random-seeds Q&amp;A** in
  `docs/concepts/pitfalls_and_faq.md` &mdash; explains the
  `np.random.default_rng(seed)` pattern, why simulation results vary
  without a seed, and why GLM fitting is deterministic but EM trainers
  benefit from multi-restart selection.
- **AGENT_GUIDE source layout** now lists `examples/tutorials/`,
  `examples/extras/`, and `docs/concepts/` &mdash; surfaces that have
  existed since v0.4.4 but were not in the agent-orientation paragraph.

### CI

- **Manual-only by default.** Five GitHub Actions workflows
  (`performance-parity`, `notebook-full-fidelity`, `helpfile-check`,
  `readme-check`, `nstat-pip-install`) are now `workflow_dispatch`-only
  on this repository, with a new `make ci-local` target for the same
  checks. The unit test, docs build, data integrity, notebook smoke, and
  cleanroom compliance gates still run automatically on every PR. (PR #144)

### Breaking changes

None.

## v0.4.4 — 2026-06-09

Documentation and packaging polish.  **No public API changes, no behavior
changes** &mdash; every importable symbol behaves identically to v0.4.3.

### Added

- **Concepts page** `rhythmic_firing_and_clinical_microelectrode.md` &mdash;
  an applied teaching arc covering rhythmic/oscillatory (tremor) cells as a
  point-process GLM with a periodic covariate, and the intraoperative
  deep-brain-stimulation microelectrode setting: firing-rate localization,
  the beta-band field-potential biomarker via `SignalObj.MTMspectrum`, and
  reading the rhythm back out with the point-process adaptive filter.  All
  synthetic data; six PubMed-verified clinical references.
- **Tutorial** `examples/tutorials/clinical_microelectrode_walkthrough.py`
  &mdash; a runnable capstone (encode → time-rescaling KS → beta spectrum →
  PPAF decode) on a simulated tremor cell.
- Five cross-page "Applying nSTAT" bridges and the supporting glossary,
  bibliography, self-check, and index entries.

### Packaging

- `pyproject.toml` now declares trove **classifiers** (Python 3.10 / 3.11 /
  3.12, plus audience / topic / license / OS / status).  Fixes the
  `python | missing` badge once this release is published to PyPI &mdash; the
  shields.io `pypi/pyversions` badge reads classifiers, which were absent
  from prior releases.

## v0.4.3 — 2026-05-31

Documentation and packaging cleanup.  Removes cross-references to
internal-only material from public-facing surfaces (README, helpfiles,
module docstrings published via Sphinx autodoc, parity notes) and
genericizes a couple of forward-looking placeholders.  **No public API
changes, no behavior changes** &mdash; every importable symbol behaves
identically to v0.4.2.

### Removed

- An internal cross-validation test that depended on tooling outside this
  distribution. Its parity targets are still exercised by the MATLAB gold
  fixtures and the existing dynamax / population-time-rescale tests.

### Edited

- `AGENT_GUIDE.md`, `docs/ClassDefinitions.md`,
  `nstat/decoding_algorithms.py`, `nstat/linear_cif.py`,
  `nstat/simulation.py`, `parity/integration_opportunities.md`,
  `parity/matlab_audit_xref.md`, `docs/extras_summary.html`,
  `pyproject.toml` &mdash; internal cross-references removed; public
  math citations (Smith &amp; Brown 2003, Truccolo 2005, Lewis &amp;
  Shedler 1979, Ogata 1981, the 2012 nSTAT paper) and the existing
  Sphinx cross-refs are preserved.

### Breaking changes

None.

## v0.4.2 — 2026-05-31

Tier 0.3 follow-ups + a docs fix.  Two new **opt-in** keyword
arguments on the PP_EM / mPPCO_EM trainers and their `_best_of`
variants — defaults unchanged, so v0.4.1 fits remain bit-exactly
reproducible.

### EM hardening — opt-in (`nstat.extras.em.dynamax_bridge`)

- **`init="log_empirical_rate"`** on `fit_point_process_em` /
  `fit_point_process_em_best_of` — seeds `x0` from
  `pinv(C) @ log(empirical_mean_rate)` so the implied initial firing
  rate matches the data instead of `exp(0) = 1`.  Removes one bad-init
  basin where EM starts with systematically wrong rates.
- **`ridge_lambda=λ`** on `fit_point_process_em` and `fit_hybrid_em`
  (and the `_best_of` variants) — biases the A M-step toward the
  identity via a Gaussian prior at `A = I`:
  `A = (S10 + λI)(S11 + λI)⁻¹`.  When `S10`, `S11 → 0` (the
  weak-observability collapse mode) the limit becomes `I` rather than
  `0`.  Try `0.1`–`1.0` if you see the `A → 0` collapse in
  `*_best_of` traces.

```python
result = fit_point_process_em_best_of(
    spike_counts, state_dim=3, n_restarts=8,
    init="log_empirical_rate",   # data-driven x0
    ridge_lambda=0.5,            # bias A toward identity
)
```

Closes the Tier 0.3 follow-up items deferred from v0.4.0 (PR #119) and
documented in `parity/methods_roadmap.md`.

### Docs fix

- **`RELEASE_READINESS.md`** PyPI setup instructions now distinguish
  the **project-level URL** (used when the project already exists on
  PyPI) from the **account-level Pending Publisher URL**
  (`https://pypi.org/manage/account/publishing/`, required for a
  project's first publish).  The v0.4.1 PyPI publish ran into this:
  the project-level URL 404s when the project doesn't exist yet, and
  the OIDC token gets rejected with `invalid-publisher`.

### Breaking changes

None.  All new parameters default to v0.4.1 behavior.

## v0.4.1 — 2026-05-31

A post-v0.4.0 polish release.  No public API changes; closes the
verification gaps surfaced by the post-release audit and ships the
infrastructure for PyPI publication.

**This is the first release configured to publish to PyPI.**  Once the
maintainer completes the one-time PyPI Trusted Publisher setup
documented in `RELEASE_READINESS.md`, the next pushed `v*` tag
auto-uploads the sdist + wheel via OIDC (no API tokens).
Pre-v0.4.1 versions were never on PyPI despite the README's
`pip install nstat-toolbox` claim; v0.4.1 makes that claim true.

### Infrastructure

- **PyPI publishing** — new `.github/workflows/publish.yml` builds and
  uploads sdist + wheel via PyPI Trusted Publisher (OIDC) on each
  `v*` tag push.  The workflow asserts the tag matches
  `pyproject.toml` at build time so a missed version bump cannot ship.
- **`extras-clusterless` CI job** — parallel to `extras-dynamax`.
  Installs `nstat-toolbox[clusterless]` (pulls JAX + `replay_trajectory_classification`)
  and runs `tests/extras/test_clusterless_bridge.py` end-to-end.
  Closes the Tier 2.1 CI story: the clusterless smoke tests no longer
  skip silently in every CI run.
- **`statsmodels>=0.15`** pinned in `[test-parity]` — the older
  `statsmodels` versions imported the private `scipy._lib._util._lazywhere`
  symbol that scipy removed, surfacing as a recurring local-only test
  failure under common conda environments.  Pinning forward resolves
  it without touching the toolbox.

### Docs / hygiene

- **`docs/extras_summary.html`** — replaced the stale "Generated as
  part of the nSTAT-python v0.3.2 release" footer line with a
  version-agnostic note (the extras namespace was introduced in v0.3.2
  and has been substantially expanded since).
- **`RELEASE_READINESS.md`** — reset from the v0.4.0 plan to the v0.5
  planning + PyPI-setup instructions.  The v0.4.0 content lives
  permanently in `RELEASE_NOTES.md` now.

### Breaking changes

None.

## v0.4.0 — 2026-05-31

A substantive minor release: the public API gains the **EM
state-space trainer family** (`fit_linear_gaussian_em`,
`fit_point_process_em`, `fit_hybrid_em` + diagnostics) in
`nstat.extras.em.dynamax_bridge`, the **multivariate (Tao 2018)
population goodness-of-fit** (`population_time_rescale`) in core, and a
flagship **clusterless decoding** bridge in
`nstat.extras.decoding.clusterless_bridge`.  No breaking changes; every
existing public symbol is preserved.  Highlights below.

### `nstat.*` (core) additions

- **`population_time_rescale(counts_list, lam_per_bin_list, *, n_tau_bins=1)`**
  → **`PopulationTimeRescaleResult`** — the Tao, Weber, Arai & Eden
  (2018) marked point-process time-rescaling goodness-of-fit.  Scores a
  *population* jointly: a ground-process KS plus a marked χ².  Catches
  inter-neuron coupling misfit that the per-neuron univariate KS
  (`FitResult.computeKSStats`) misses — e.g., a synchronous-pair model
  whose per-neuron univariate KS both pass is rejected by the population
  ground-process KS at p≈3e-49.  Pure NumPy/SciPy, additive — the
  existing univariate `computeKSStats` and its MATLAB-gold fixtures are
  untouched.  Python-only extension (the 2018 method postdates the 2012
  MATLAB toolbox).

### `nstat.extras.em.dynamax_bridge` (state-space EM — first user-facing release)

The EM trainer family lands publicly for the first time in this
release.  The trainers shipped via `[dynamax]` (JAX, ~200 MB) and are
deliberately excluded from `[all-extras]`:

- **EM trainers** (`KF_EM` / `PP_EM` / `mPPCO_EM` equivalents):
  `fit_linear_gaussian_em`, `fit_point_process_em`, `fit_hybrid_em` +
  result dataclasses.
- **Inference** (PPDecodeFilter / PP_fixedIntervalSmoother equivalents):
  `cmgf_poisson_filter`, `cmgf_poisson_smoother`.
- **Tier 0.1 — full PLDS identifiability gauge** (`_canonicalize_gauge`):
  pins the `GL(d)` gauge freedom to a canonical form (whiten + SVD-rotate
  + sign-fix) once after EM convergence.  Across-seed `|ΔC|` drops from
  ~460 (with NaN) → ~0.75 (PP) / ~0.15 (hybrid); the returned `C`
  satisfies `CᵀC = diag(S²)` to machine precision.
- **Tier 0.2 — true held-out predictive log-likelihood**:
  `point_process_predictive_ll` / `hybrid_predictive_ll` + `PredictiveLogLik`.
  The honest convergence / model-comparison metric (Gauss-Hermite
  quadrature over the latent Gaussian predictive + exact MVN for the
  Gaussian channel), replacing the surrogate Gaussian-smoother trace.
  Pure NumPy (no dynamax/JAX), runs in the base test suite.
- **Tier 0.3 — multi-restart selection** (the recommended workflow on
  real data): `fit_point_process_em_best_of` / `fit_hybrid_em_best_of`
  → `MultiRestartResult`.  Compose Tier 0.1 + 0.2: split by time, fit
  N seeds on train, score each on the held-out tail, return the best.
  Automatically discards the weak-observability `A → 0` collapses that
  Tier 0.2 surfaced.

### `nstat.extras.decoding.clusterless_bridge` (new — flagship)

- **`fit_clusterless_decoder` / `fit_clusterless_classifier`** +
  `ClusterlessDecoderResult` / `ClusterlessClassifierResult`.  Thin
  bridge to MIT-licensed `replay_trajectory_classification`
  (Denovellis et al. 2021, eLife) for marked point-process decoding (no
  spike sorting required) and trajectory-type classification (replay
  vs. local).  The modern descendant of nSTAT's PPAF / PPHF filters.
  New `[clusterless]` opt-dep group (JAX-heavy; not in `[all-extras]`).

### Hygiene / infrastructure

- **Notebook-fidelity date-volatility fixed**: dropped the wall-clock
  `generated_on` field from `parity/notebook_fidelity.yml`'s generator.
  Eliminates the recurring local-only `make test` failure on dev
  machines with the MATLAB checkout.
- **Version-drift guards strengthened**: `tests/test_version_sync.py`
  now also fails loudly on drift between `pyproject.toml` and
  `docs/conf.py` `release` / `AGENT_GUIDE.md` `Package version` — both
  drifted silently to 0.3.1 before v0.4.0 prep caught them.
- **`docs/changes/`** — a published `What's New` tree of per-iteration
  HTML change summaries at `https://cajigaslab.github.io/nSTAT-python/whats_new.html`.

### Documentation

- `docs/extras/em_dynamax.md` — full caveats for PP_EM/mPPCO_EM,
  observability discussion, and the recommended `*_best_of` workflow.
- `docs/extras/decoding_clusterless.md` — new help file for the
  clusterless bridge.
- `parity/methods_roadmap.md` — Tier 0.1 / 0.2 / 0.3 / 1.1 / 2.1 all
  marked SHIPPED.  Remaining: Tier 3 (CLDS / NPNR / GP-GLM) +
  data-driven-init / A-Q-ridge follow-ups for PP_EM.
- `RELEASE_READINESS.md` — pre-release audit + tag checklist (this
  file's working companion; can be deleted post-tag or reset to next
  release's planning).

### Breaking changes

None.  Every pre-v0.4.0 public symbol is preserved.

## v0.3.2 — 2026-05-26

Inaugural release of the **`nstat.extras` namespace** — a monorepo addon
space (modeled after `scikit-learn-contrib`) for Python-only features
that have no MATLAB nSTAT counterpart.  The core `nstat.*` namespace
remains under the strict MATLAB-parity contract; `nstat.extras.*` is
free to evolve at minor-release speed and depends on opt-in third-party
libraries declared in `pyproject.toml`'s `[project.optional-dependencies]`.

### New: `nstat.extras` subpackages

- **`nstat.extras.interop`** — `Trial` / `SpikeTrainCollection` / `nspikeTrain`
  converters for the wider Python neuro-data stack (#93).
  - `interop.neo` — `to_neo_spiketrain`, `from_neo_spiketrain`, `to_neo_segment`
    (install `[neo]`).
  - `interop.pynapple` — `to_pynapple_ts`, `to_pynapple_with_support`,
    `from_pynapple_ts`, `to_pynapple_tsgroup` (install `[pynapple]`).
  - `interop.nwb` — `nwb_units_to_collection`, `read_nwb_path` with
    `obs_intervals` / `time_window=` support and explicit fallback
    warning when neither is available (install `[nwb]`).
- **`nstat.extras.validation`** — Python-side cross-validation bridges
  that triangulate nstat's MATLAB-faithful estimates against
  independent reference implementations.  Three GLM oracles + one
  Kalman oracle now form a complete cross-validation triangle:
  - `validation.nemos_bridge.cross_validate_poisson_glm` against
    Flatiron's NeMoS Poisson GLM — ~5e-3 agreement (#93).
  - `validation.pykalman_bridge.cross_validate_kalman` against
    pykalman.  After the AUDIT D3 correction (see below), filter
    agrees ~2.6e-3, smoother ~1.6e-4 (#93, #102).
  - `validation.statsmodels_bridge.cross_validate_poisson_glm` against
    statsmodels — both use IRLS, agreement ~1e-9 (machine precision),
    making this the **tightest** cross-validation oracle in the
    extras namespace (#100).
- **`nstat.extras.metrics`** — modern spike-train distance metrics
  (#93).
  - `metrics.spike_distances.{isi,spike,spike_synchronization,pairwise_spike_distance_matrix}`
    via PySpike (install `[metrics]`).
- **`nstat.extras.em`** — EM-trained state-space models via Dynamax
  (#104).
  - `em.dynamax_bridge.fit_linear_gaussian_em` — KF_EM equivalent.
    Foundation for closing the AUDIT_REPORT §3.2 gap (19 unported
    MATLAB EM methods, ~7,500 LOC) without re-implementing.  PP_EM
    and mPPCO_EM follow in subsequent releases.

### New: shared infrastructure

- `nstat/extras/_lazy.py` — `require_optional` helper centralizes the
  "lazy-import or actionable ImportError" pattern across all six
  bridges, with a uniform error-message format embedding the exact
  `pip install nstat-toolbox[…]` line (#96).

### Fixed: AUDIT D3 misdiagnosis

The originally-cataloged D3 entry in `AUDIT_REPORT.md` claimed
`DecodingAlgorithms.kalman_fixedIntervalSmoother` was a Python-side
approximation of MATLAB's exact augmented-state smoother.  Investigation
(driven by the new pykalman bridge) showed this was wrong: the Python
implementation IS a faithful port of MATLAB's algorithm.  The
previously-reported ~0.4-unit smoother disagreement was a
fixed-lag-vs-RTS comparison — apples to oranges.  The pykalman bridge
now correctly calls `kalman_smoother` (proper RTS) instead, and
disagreement collapses to ~1.6e-4 (#102).

### New: optional-dependency groups in `pyproject.toml`

- `[neo]` (neo + quantities)
- `[pynapple]` (pynapple ≥ 0.7)
- `[nwb]` (pynwb ≥ 2.8)
- `[metrics]` (pyspike ≥ 0.8)
- `[nemos]` (nemos ≥ 0.2)
- `[test-parity]` (nemos + pykalman + statsmodels + nitime)
- `[dynamax]` (dynamax + JAX) — heavyweight; deliberately **not** in
  `[all-extras]` (the explicit `HEAVY_OPT_OUT_OF_ALL_EXTRAS` pattern).
- `[all-extras]` — install every functional extras module except
  `[dynamax]`.

### New: CI gates

- `tests/test_pyproject_consistency.py` (#95) — four structural
  contracts on `[project.optional-dependencies]`: every non-placeholder
  group has real deps, `[all-extras]` is a true union, README install
  lines reference real groups, every extras subpackage has a backing
  dep group.  Caught a real `[dynamax]`/`[all-extras]` drift on first
  run.
- `extras-functional` CI job in `.github/workflows/ci.yml` (#101)
  installs `[dev,all-extras]` and runs every bridge against its real
  backing library — closes the false-safety gap where
  `pytest.importorskip` made `[dev]`-only CI silently skip the
  functional tests.  Caught a real `model.intercept_` regression in
  the NeMoS bridge on first run.

### New: oracle for time-rescaling KS test

`tests/parity/_third_party/time_rescale_oracle.py` (#103) — clean-room
reference implementation of the Brown / Barbieri / Ventura / Kass /
Frank time-rescaling theorem KS test (Neural Computation 2002,
14:325–346).  Will be wired into a full `FitResult.computeKSStats`
comparison harness in a subsequent release.

### Docs

- `README.md` adds a "Related Python projects" section (#93, #100,
  #105) with the install-command matrix and pointers to ecosystem
  peers (SpikeInterface, Elephant, Dynamax, ssqueezepy).
- `AGENT_GUIDE.md §5.6` updated to name a concrete library / extras
  module for every "what nstat is NOT" scope gap (#93).
- `parity/integration_opportunities.md` provides the upstream-metadata
  audit driving these decisions.
- `docs/extras.rst` — per-tier autosummary index (#94).
- `docs/extras/` — six per-bridge narrative usage guides (#98).
- `docs/extras_summary.html` — self-contained landing page at
  https://cajigaslab.github.io/nSTAT-python/extras_summary.html
  (#99, #105).
- `examples/extras/` — six runnable demo scripts, one per bridge,
  exercised end-to-end in CI (#97).

### Independence

Every bridge is **Python-side only**.  No new coupling to the MATLAB
`cajigaslab/nSTAT` repository is introduced — confirmed by
`tests/test_cleanroom_boundary.py` and a regression test in
`tests/extras/test_extras_namespace.py::test_extras_independence_no_matlab_runtime_imports`.

---

## v0.3.1 — 2026-05-21

Post-audit cleanup release.  No public API breakage; deprecation warnings
introduced for legacy ``FitResult.lambda_*`` aliases (see v0.3.0 notes
below).

### Bug fixes

- **`Analysis.GLMFit`** now returns a ``GLMFitResult`` dataclass with both
  named-field access (``result.AIC``, ``result.loglik``) and tuple-unpack
  back-compat (``lambda_sig, b, dev, stats, AIC, BIC, logLL, dist = result``).
- **`SpikeTrainCollection.toSpikeTrain`** maxTime now sums per-train
  durations.  Homogeneous-collection behaviour unchanged.
- **`SpikeTrainCollection.getNST`** is non-destructive (copy-then-resample).
- **`SpikeTrainCollection.addSingleSpikeToColl`** is amortised O(1) per
  add (was O(n²)).
- **`Analysis.run_analysis_for_neuron`** narrows broad ``except Exception``
  to ``(LinAlgError, ValueError, ZeroDivisionError, FloatingPointError)``
  with a ``RuntimeWarning`` instead of silent failure.
- **`simulate_cif_from_stimulus`** added to the public API
  (``nstat.simulate_cif_from_stimulus``).  Closes three previously-broken
  example scripts (``examples/basic_data_workflow.py``,
  ``examples/fit_poisson_glm.py``, ``examples/simulate_population_psth.py``).
- **`matplotlib.use("Agg")`** no longer called at module import time in
  any ``nstat/`` module.  User-chosen backends survive ``import nstat``.
- **`nstat.fit._matplotlib_version_tuple`** parses release-candidate /
  development version strings (e.g. ``3.9.0rc1``) without crashing.
- **`nspikeTrain.computeStatistics`** — burst-statistics double-``+1.0``
  is documented inline as intentional MATLAB-parity, not a bug.
- **`SpikeTrainCollection.ssglm`** and **`ssglmFB`** now accept an
  optional ``rng: np.random.Generator`` parameter for reproducible
  Q0-jitter.  Legacy ``np.random.rand`` calls removed.

### New features

- **`Analysis.GLMFit`** exposes a true Bernoulli/Poisson log-likelihood at
  ``result.loglik`` (and ``stats["loglik"]``).  AIC = -2·loglik + 2·k
  now holds.  Legacy MATLAB-style hybrid retained at ``result.logLL``.
- **`nstat.apply_plot_style`**, **`nstat.set_plot_style`**, and
  **`nstat.get_plot_style`** exported from the package root.  Paper-example
  scripts accept ``--plot-style {modern,legacy}`` (default ``legacy``).
- **`ensure_example_data`** honours ``NSTAT_OFFLINE=1`` and emits an
  actionable error pointing at ``nstat-install --download-example-data``.
- **`tools/parity/diff_against_matlab.py`** (Phase 4.1) — new tool to
  diff against the upstream MATLAB toolbox.

### Refactors (non-breaking)

- **`nstat.core`** split: ``nspikeTrain`` extracted to
  ``nstat/_spike_train_impl.py``.  ``core.py`` re-exports.
- **`nstat.trial`** split: ``TrialConfig`` + ``ConfigCollection``
  extracted to ``nstat/_trial_config_impl.py``.  ``trial.py`` re-exports.
- **`FitResult`** lambda aliases (``lambda_obj``, ``lambda_model``,
  ``lambdaCov``, etc., 9 historical aliases) emit ``DeprecationWarning``.
  ``lambda_signal`` (canonical) and ``lambdaSignal`` (MATLAB-style) are
  retained without warning.
- **`scipy.signal.filtfilt`** lazy-imported in the one method that
  uses it.
- Type-hint hygiene: ``float | None`` over ``float = None`` in public
  signatures.

### Documentation

- **`AGENT_GUIDE.md`** (toolbox-usage guide for AI agents) added at
  repo root.
- **`CLAUDE.md`** (repo-maintenance playbook) added as a local-only
  config (gitignored); see ``AGENT_GUIDE.md`` for the shared agent
  guidance.
- **Notebook tracker-stub banners** — 11 helpfile-derived notebooks
  prefixed with a markdown banner explaining they are MATLAB-parity
  scaffolding (not executable Python tutorials).
- **Notebook link paths** in ``docs/Examples.md`` and
  ``docs/ClassDefinitions.md`` corrected (``../notebooks/...``).
- **PubMed citation** hyperlinked in ``README.md``.
- **CITATION.cff** gained ``version`` and ``date-released`` fields.

### Repository structure / reproducibility

- **Branch protection on ``main``** now requires
  ``paper-gallery-artifacts``, ``parity-report-artifacts``, ``docs-build``
  status checks (closes the largest pre-v0.3.1 reproducibility gap).
- **CI cache key** in ``notebook-full-fidelity.yml`` bumped to include
  ``hashFiles('nstat/data/manifest.json')`` so figshare-dataset upgrades
  invalidate stale caches.
- **Python version sync** — ``deploy-docs.yml`` and ``docs-build``
  both pin to 3.12.
- **`MPLBACKEND=Agg`** set at workflow level in ``ci.yml``.

### Removed / Deprecated

- ``nstat/_compat.py`` deleted (was a dead helper with zero callers).
- ``examples/paper/figures/`` directory marked deprecated (canonical
  figure tree is ``docs/figures/``).

---

## v0.3.0 — 2026-03-11 ("Full MATLAB Parity")

Initial public release after the 2026-03 cross-toolbox audit.  See
``AUDIT_REPORT.md`` for the audit catalogue (466 of 484 MATLAB methods
ported, 13 MATLAB-side bugs discovered and filed upstream).
