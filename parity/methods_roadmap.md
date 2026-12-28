# Methods incorporation roadmap (2026 review)

> Companion to [`integration_opportunities.md`](integration_opportunities.md).
> That document surveyed the **Python library ecosystem** (which libraries
> to bridge).  This one is a prioritized **methods/algorithms** plan: what
> capabilities to add next, drawn from a 2026 deep-dive of the toolbox plus
> a literature scan (2022–2026).  Every item respects the project's
> independence rule (Python-side only, no MATLAB-repo coupling) and the
> core-vs-`extras` decision rule.
>
> Generated 2026-05-28.  Last refresh 2026-06-10 — Tiers 0.1/0.2/0.3 (plus
> the v0.4.2 follow-ups), 1.1, and 2.1 are now marked SHIPPED.

---

## How to read this

Each item lists: **what** it is, **the gap** it fills in nSTAT, **core vs
extras** placement, **difficulty** (thin wrapper / moderate port / large
research effort), and **license/dep** notes.  Items are grouped by tier;
within a tier they are ordered by (value × feasibility).

The independence + core/extras rules from CLAUDE.md are binding:
- A method that exists in MATLAB nSTAT or has a `parity/manifest.yml`
  entry → **core** (`nstat/`).
- A Python-only method, or one needing deps outside the core set
  (PyTorch/JAX/GP libs) → **`nstat.extras`**.
- New optional deps go in `pyproject.toml [project.optional-dependencies]`
  with a backing-group entry recognized by
  `tests/test_pyproject_consistency.py`.

---

## Tier 0 — Finish the in-flight EM work (highest priority)

These are not new methods; they close the gap surfaced by the 2026
deep-dive of `nstat.extras.em.dynamax_bridge` (the PP_EM / mPPCO_EM
trainers).  The trainers fit the **observation model** correctly (firing
rates; hybrid Gaussian `R`) and are numerically stable.  As of Tier 0.1
(below) the latent `A`/`C` are also pinned to a **canonical PLDS gauge**;
the residual non-uniqueness is *local-optima* multiplicity, not gauge
freedom.

### 0.1 Full PLDS identifiability constraints (`PP_EMCreateConstraints` equivalent) — SHIPPED

- **What:** Pin the full PLDS gauge so `A`/`C` are a unique, seed-stable
  canonical representative.  MATLAB nSTAT does this in
  `PP_EMCreateConstraints` / `mPPCO_EMCreateConstraints`.
- **Done:** `_canonicalize_gauge` applies the standard LDS canonical form
  **once after EM convergence** — whiten the latent (`M^{-1/2}`,
  pins the symmetric DOF) + SVD-rotate the stacked emission matrix
  (orthogonal columns, descending singular values, pins the residual
  `O(d)`) + sign-fix (pins the `2^d` flips).  Applied per-iteration it
  fought the Newton trust-region and blew up (`|C|~10²`, NaN), so the
  in-loop step is only a cheap diagonal scale pin (`_canonical_scale`).
  The returned `C` satisfies `CᵀC = diag(S²)` to machine precision —
  asserted by `test_fit_{point_process,hybrid}_em_gauge_is_canonical`.
- **Validation outcome:** the original plan was to switch the EM tests
  to true `A`/`C` recovery once the gauge was pinned.  In practice the
  gauge is now pinned but EM still reaches **different local optima**
  across seeds (genuinely different likelihoods), so parameter recovery
  remains ill-posed for a *single* fit.  The tests therefore assert the
  canonical *structural* invariant (`CᵀC` diagonal + descending + sign
  convention + bounded `|C|`) — the identifiable counterpart — plus the
  observation-space targets (rate tracking; hybrid `R`).  True
  parameter recovery needs multi-restart model selection (see 0.2 /
  below).
- **Placement:** `extras` (`em.dynamax_bridge`).

### 0.2 Held-out predictive-likelihood diagnostic — SHIPPED

- **What:** A proper convergence/quality metric for the EM trainers: the
  true Poisson (and Gaussian) held-out log-likelihood under the fitted
  parameters, replacing the surrogate Gaussian-smoother log-likelihood
  (not a valid objective — the IRLS pseudo-observations are re-linearized
  each iteration).
- **Done:** `point_process_predictive_ll` / `hybrid_predictive_ll` +
  `PredictiveLogLik` in `em.dynamax_bridge`.  A pure-NumPy (no-dynamax)
  causal forward filter records the one-step-ahead predictive state; the
  Poisson channel is scored by Gauss-Hermite quadrature of the true
  Poisson likelihood (integrating over latent uncertainty, not plugging
  in the mean rate), the Gaussian channel by its exact MVN predictive
  density.  Validated against an independent exact-Kalman predictive LL
  (Gaussian channel) and by model-selection ranking (true params beat
  flat/homogeneous/collapsed). Runs in the base unit suite (no JAX).
- **Finding (now documented):** the diagnostic exposes a real PP_EM
  limitation — under **weak observability** (few neurons / small
  loadings) PP_EM converges to degenerate dynamics (`A → 0`, inflated
  `C`/`Q`) whose held-out predictive LL is *worse than a constant-rate
  model*; with strong observability `A` is recovered and held-out LL
  improves.  See `docs/extras/em_dynamax.md` (observability caveat).
- **Placement:** `extras`.

### 0.3 Harden PP_EM convergence under weak observability — SHIPPED (multi-restart)

- **What:** Stop the `A → 0` collapse on weakly-observable data and
  resolve the local-optima multiplicity left by Tier 0.1.
- **Done:** `fit_point_process_em_best_of` /
  `fit_hybrid_em_best_of` (+ `MultiRestartResult`) compose Tier 0.1's
  canonical gauge with Tier 0.2's true held-out predictive
  log-likelihood: split the observations into train + held-out tail,
  fit PP_EM with `n_restarts` random seeds on the train segment, score
  each fit on the held-out tail, return the best.  This is now the
  **recommended workflow** for PP_EM on real data — single-fit
  `fit_point_process_em` is retained as a low-level primitive for
  bit-exact reproducibility, but degenerate collapses are automatically
  discarded by the selector.  Docs caveat in
  `docs/extras/em_dynamax.md` updated accordingly.
- **Tier 0.3 follow-ups — SHIPPED (v0.4.2):** the deeper M-step
  regularization options promised in the original Tier 0.3 plan are
  now available as **opt-in** keyword arguments (defaults unchanged,
  so v0.4.1 fits are bit-exact reproducible):
  - `init="log_empirical_rate"` on `fit_point_process_em` and
    `fit_point_process_em_best_of` — seeds `x0` from
    `pinv(C) @ log(empirical_mean_rate)` so the implied initial rate
    matches the data.
  - `ridge_lambda=λ` on `fit_point_process_em` / `fit_hybrid_em` and
    their `_best_of` variants — biases the A M-step toward the
    identity via a Gaussian prior at `A=I` (limit when `S10, S11 → 0`
    becomes `I`, not `0`).  Test asserts the directional property on a
    weak-observability fixture.
- **Placement:** `extras`. **Difficulty:** Moderate (delivered as a
  thin composition of the Tier 0.1 + 0.2 building blocks).

---

## Tier 1 — Core goodness-of-fit extensions (cheap, parity-adjacent)

### 1.1 Multivariate & marked time-rescaling KS test — SHIPPED (multivariate)

- **What:** Multivariate (Tao, Weber, Arai, Eden 2018) and discrete-time
  (Haslinger, Pipa, Brown 2010) extensions of the time-rescaling theorem.
  Univariate rescaling KS plots can pass while a model misses inter-neuron
  coupling; the multivariate version catches exactly those failures.
- **Done:**
  - *Discrete-time (Haslinger 2010)* was **already present** — the
    `_ksdiscrete` random-rescaling helper + `computeKSStats(..., dt_correction=1)`,
    with the `ksdiscrete_exactness.mat` gold fixture.
  - *Multivariate / marked (Tao 2018)* is **new**:
    `nstat.population_time_rescale` → `PopulationTimeRescaleResult`
    (core, `nstat/fit.py`).  A ground-process KS (pooled
    `λ_• = Σ λ_k`) plus a marked-region Pearson `χ²`.  Validated: the
    ground KS rejects a synchronous-pair model whose *per-neuron*
    univariate KS both pass (the canonical coupling miss); the `χ²`
    independently catches relative-allocation misfit.  Pure NumPy/SciPy.
- **Placement:** **core** (`nstat/fit.py`).  No `parity/manifest.yml`
  entry: the 2018 method postdates the 2012 MATLAB toolbox, so there is
  no MATLAB counterpart / `matlab_gold` fixture (documented as a
  Python-only extension in the docstring + ClassDefinitions).
- **Difficulty:** Thin (~0.5 day); pure NumPy/SciPy.
- **References:** [Multivariate time-rescaling (PMC3090500)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3090500/),
  [Discrete-time rescaling (PMID 20608868)](https://pubmed.ncbi.nlm.nih.gov/20608868/),
  [Common GOF framework via marked PP rescaling (PMC6208891)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6208891/).

---

## Tier 2 — Flagship `extras` bridge (shares nSTAT's point-process-filter math)

### 2.1 Clusterless / marked point-process state-space decoding + trajectory classification — SHIPPED

- **What:** Bayesian state-space decoders that (a) use a **marked
  point-process** observation model — spike-waveform features replace
  spike sorting (clusterless) — and (b) classify the *trajectory type*
  (e.g., replay vs. local) via a discrete latent state on top of the
  continuous decode.  This is the modern descendant of the exact PPAF/PPHF
  point-process filters nSTAT already implements.
- **Done:** `nstat.extras.decoding.clusterless_bridge` ships
  `fit_clusterless_decoder` and `fit_clusterless_classifier` (plus
  `ClusterlessDecoderResult` / `ClusterlessClassifierResult`),
  thin-wrapping
  [`replay_trajectory_classification`](https://github.com/Eden-Kramer-Lab/replay_trajectory_classification)
  with sensible defaults (single `Environment` + `RandomWalk` for the
  decoder, 2-state `continuous`/`fragmented` with `DiagonalDiscrete`
  for the classifier) and converting the upstream `xarray.Dataset`
  output to plain-NumPy dataclasses.  LICENSE verified: MIT (compatible
  with our GPL-2.0).  New `[clusterless]` opt-dep group; like
  `[dynamax]` it pulls JAX (~200 MB) and is deliberately excluded from
  `[all-extras]`.  Drift guards updated
  (`HEAVY_OPT_OUT_OF_ALL_EXTRAS`, `EXPECTED_GROUP_FOR_MODULE`,
  `EXPECTED_DOC_STEM_FOR_BRIDGE`, `DOC_TO_EXAMPLE`,
  `EXAMPLE_BACKING_PACKAGE`).
- **Placement:** `extras` (new `nstat.extras.decoding` subpackage).
- **Original difficulty estimate:** Thin-to-moderate bridge to
  [`replay_trajectory_classification`](https://github.com/Eden-Kramer-Lab/replay_trajectory_classification)
  (Denovellis et al. 2021, eLife). **Verify the LICENSE** (likely MIT)
  before adding the dep, per the independence rule.
- **References:** [Denovellis 2021 eLife](https://elifesciences.org/articles/64505),
  [clusterless marked-PP filter (PMC4805376)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4805376/).

---

## Tier 2.2 — Spatial / spatiotemporal point processes (`extras`) — SHIPPED

### 2.2 `nstat.extras.spatial` — LGCP rate maps, inhomogeneous GoF, discrete-time rescaling — SHIPPED

- **What:** The Python-only companion to the bci-curriculum's two
  point-process chapters (*Spatial Point Processes*, Ch. 5;
  *Spatiotemporal Point Processes*, Ch. 6).  Three pure-NumPy/SciPy
  capabilities with no MATLAB counterpart:
  1. **LGCP rate maps by the Laplace approximation** — bin counts → a
     Matérn GP prior on `log Λ` → Newton/IRLS to the posterior mode →
     a **log-normal credible band** that widens in data-sparse cells
     (Rasmussen-Williams Alg. 3.1; Diggle 2013).
  2. **Inhomogeneous second-order goodness-of-fit** — the SOIRS-reweighted
     pair correlation `g(r)`, the inhomogeneous `K`/`L` functions
     (Baddeley-Møller-Waagepetersen 2000), nearest-neighbour F/G/J, and a
     Monte-Carlo global-rank envelope (Myllymäki et al. 2017), with the
     plug-in-bias / held-out-λ̂ caveat flagged (Shaw et al. 2021).
  3. **Discrete-time-rescaling KS correction** — the Haslinger-Pipa-Brown
     (2010) randomized PIT `u_j = [∏(1−p_k)]·(1 − r_j·p_{k_j})` that fixes
     the false-rejection of a correct model at finite bin width, plus
     marked / multivariate (finite-channel) rescaling
     (Gerhard-Haslinger-Pipa 2011).
- **Done:** `nstat.extras.spatial` ships `lgcp_fit` → `LGCPResult`
  (`.rate_map(level=...)`), `pair_correlation` / `k_inhom` / `l_function`
  / `nearest_neighbour_FGJ` / `global_envelope` (+ `EnvelopeResult`), and
  `marked_time_rescaling` / `uncorrected_rescaled` / `corrected_rescaled`
  / `multivariate_time_rescaling` (+ `MarkedGOFResult`).  Optional bridges
  (lazy import, graceful install hint): `hawkes_bridge.fit_hawkes_exp`
  (`tick`, `[hawkes]`), `dpp_bridge.sample_dpp` (`DPPy`, `[dpp]`) with a
  **dependency-free** inline NumPy eigen-sampler `sample_l_ensemble`
  fallback, and an optional `gpflow` LGCP path (`[spatial-gp]`).  The
  **core runs with only the already-present numpy/scipy** — no extra to
  install.
- **Placement:** `extras` (new `nstat.extras.spatial` subpackage).
  **Parity preserved:** Python-only, no MATLAB `.m` counterpart, so
  **no `parity/manifest.yml` entry** — the whole point of the opt-in
  `extras/` namespace.  The `[spatial-gp]` / `[hawkes]` / `[dpp]` groups
  are deliberately excluded from `[all-extras]` (heavy / niche), like
  `[dynamax]` and `[clusterless]`.  Drift guards updated
  (`HEAVY_OPT_OUT_OF_ALL_EXTRAS`, `EXPECTED_GROUP_FOR_MODULE` +
  `CORE_NO_DEP_MODULES`, `EXPECTED_DOC_STEM_FOR_BRIDGE`).
- **References:** [Rasmussen & Williams 2006](https://gaussianprocess.org/gpml/),
  Baddeley-Møller-Waagepetersen 2000 (Statistica Neerlandica 54:329),
  [Myllymäki et al. 2017 (JRSS-B 79:381)](https://doi.org/10.1111/rssb.12172),
  Shaw-Møller-Waagepetersen 2021 (ANZJS 63:93),
  [Haslinger-Pipa-Brown 2010 (Neural Comput 22:2477)](https://pubmed.ncbi.nlm.nih.gov/20608868/),
  Gerhard-Haslinger-Pipa 2011 (Neural Comput 23:1452),
  Kulesza-Taskar 2012, Bacry et al. 2018 (JMLR 18).

### Done (v0.6.0 spatiotemporal extension)

Extends Tier 2.2 from static spatial `(x, y)` patterns to full space-time
`(x, y, t)` patterns.  Six new pure-NumPy/SciPy modules ship in
`nstat.extras.spatial`, all original implementations directly from the
published equations cited below (no external package ported):

1. **Space-time kernel intensity** (`st_intensity.py`) —
   `intensity_st_kde` gives a boundary-corrected product-kernel
   estimate `lambda_hat(x, t)` (Diggle 2013, Ch. 7; Diggle 1985)
   returning `STIntensityResult` with an `.evaluate(x, t)` method.
2. **Space-time inhomogeneous second-order goodness-of-fit**
   (`spatiotemporal_gof.py`) — `k_st_inhom` / `pair_correlation_st` are
   the SOIRS-reweighted space-time `K`-function and pair correlation
   (Diggle-Chetwynd-Haggkvist-Morris 1995; Gabriel-Diggle 2009;
   Møller-Ghorbani 2012), and `global_envelope_st` is the Monte-Carlo
   global-rank envelope test (Myllymäki et al. 2017) extended to the
   flattened `(r, t)` surface.
3. **Space-time Hawkes / ETAS branching EM** (`spatial_hawkes.py`) —
   `em_spatial_hawkes` fits a homogeneous-background, isotropic
   -Gaussian-in-space x exponential-in-time self-exciting process
   (Veen-Schoenberg 2008; Ogata 1998), with the branching ratio
   recovered directly (both kernel factors are individually
   normalised); `simulate_spatial_hawkes` is the companion
   branching/Poisson-cluster simulator (Møller-Rasmussen 2005).
4. **Kronecker-Laplace spatiotemporal LGCP** (`lgcp_st.py`) —
   `lgcp_st_fit` places a separable Matérn-GP prior on the log-rate
   over a 3-D `(x, y, t)` grid and finds the posterior mode by a
   matrix-free conjugate-gradient Newton/IRLS solve (Rasmussen-Williams
   2006; Saatçi 2011) with a Hutchinson stochastic-diagonal posterior
   -variance estimator (Hutchinson 1990; Bekas-Kokiopoulou-Saad 2007),
   returning `LGCPSTResult` with a `.rate_map(t, level=...)`
   log-normal credible band.
5. **LGCP-background Cox-Hawkes** (`cox_hawkes.py`) — `fit_cox_hawkes`
   composes an LGCP background with spatial-Hawkes excitation
   (Miscouridou et al. 2022) via a deterministic (no-RNG) alternating
   declustering EM with an exact weighted-histogram background M-step;
   `simulate_cox_hawkes` is the matching LGCP-background-immigrants +
   Hawkes-cascade simulator.
6. **Modulated-renewal conditional-ISI process** (`modulated_renewal.py`)
   — `fit_modulated_renewal` fits a rate-modulated renewal CIF
   (Barbieri-Quirk-Frank-Wilson-Brown 2001; Cox 1955) by alternating a
   Poisson-GLM beta-step against a 1-D renewal-shape theta-step, with
   `renewal_hazard`/`renewal_cdf` (Chhikara-Folks 1974/1989) exposing
   the gamma / inverse-Gaussian renewal primitives used for the
   time-rescaling goodness-of-fit tie (Brown et al. 2002).

**Placement / parity:** `extras` (same `nstat.extras.spatial`
subpackage); Python-only, no MATLAB counterpart, no
`parity/manifest.yml` entry.  Four new demo scripts
(`examples/extras/spatial_stlgcp_microelectrode_demo.py`,
`spatial_gof_ecog_demo.py`, `spatial_hawkes_ecog_demo.py`,
`modulated_renewal_microelectrode_demo.py`) exercise the six modules on
realistic microelectrode-array / ECoG-grid geometries with fully
synthetic data.

**References:** Diggle PJ (1985, JRSS-C 34:138), Diggle PJ (2013,
*Statistical Analysis of Spatial and Spatio-Temporal Point Patterns*
3rd ed., Ch. 7), Diggle-Chetwynd-Haggkvist-Morris 1995 (Stat Methods Med Res 4:124),
Gabriel-Diggle 2009 (Statistica Neerlandica 63:43), Møller-Ghorbani 2012
(Statistica Neerlandica 66:472), Veen-Schoenberg 2008 (JASA 103:614),
Ogata 1998 (Ann Inst Statist Math 50:379), Zhuang-Ogata-Vere-Jones 2002
(JASA 97:369), Møller-Rasmussen 2005 (Adv Appl Probab 37:629),
Rasmussen & Williams 2006 (Alg. 3.1), Saatçi 2011 (PhD thesis,
Cambridge), Wilson-Nickisch 2015 (ICML, KISS-GP), Hutchinson 1990
(Comm Statist Sim Comput 19:433), Bekas-Kokiopoulou-Saad 2007 (Appl
Numer Math 57:1214), Miscouridou-Bhatt-Mohler-Flaxman-Mishra 2022
(TMLR, Cox-Hawkes), Barbieri-Quirk-Frank-Wilson-Brown 2001 (J Neurosci
Methods 105:25), Cox 1955 (JRSS-B 17:129), Chhikara-Folks 1974 (JASA
69:250) / 1989 (*The Inverse Gaussian Distribution*, Marcel Dekker),
Brown et al. 2002 (Neural Comput 14:325).

---

## Tier 3 — Deeper state-space / encoding methods (moderate ports)

### 3.1 Conditionally Linear Dynamical Systems (CLDS)

> **Gaussian observations implemented** in `nstat.extras.latents.clds`,
> from the paper and with NumPy/SciPy only.  The authors' repository had no
> license (checked 2026-12-27), so none of its code is used.  Poisson
> observations are next.

- **What:** Linear dynamics *conditioned* on task/behavioral covariates via
  Gaussian-process priors — interpretable, Kalman-tractable, but captures
  condition-dependent/nonlinear dynamics; works in data-limited regimes.
- **Gap:** An interpretable upgrade to nSTAT's linear Kalman / PLDS-EM
  decoders that stays faithful to the "interpretable state-space" ethos
  (vs. black-box LFADS).
- **Placement:** `extras`. **Difficulty:** Moderate port (recent paper;
  check for released code first). Builds on the LDS-EM machinery already
  in `em.dynamax_bridge`.
- **Reference:** [Geadah et al., NeurIPS 2025, arXiv:2502.18347](https://arxiv.org/abs/2502.18347).

### 3.2 Bayesian nonparametric (non-)renewal point processes (NPNR)

- **What:** Sparse-variational-GP generalization of modulated renewal
  processes; nonparametric prior over the conditional ISI distribution,
  with automatic relevance determination for history dependence beyond
  renewal order.
- **Gap:** nSTAT GLMs assume parametric history filters + Poisson/exponential
  ISI structure.  NPNR models non-renewal ISI variability nonparametrically
  — it directly *characterizes* the rescaled-ISI structure nSTAT currently
  only *tests* (KS).  Strong complement to Tier 1.1.
- **Placement:** `extras` (PyTorch/JAX-backed). **Difficulty:**
  Moderate-to-large; best as a wrapper of the authors' code if released.
- **Reference:** [NeurIPS 2023 / bioRxiv 2023.10.15.562381](https://www.biorxiv.org/content/10.1101/2023.10.15.562381v1.full).

### 3.3 Nonparametric GP coupling/history filters for GLMs

- **What:** Infer GLM stimulus/history/coupling filters as continuous-time
  GP functions via sparse variational inference — auto-learns the filter
  temporal span; no hand-chosen raised-cosine/spline basis.
- **Gap:** nSTAT (and NeMoS) use fixed basis expansions.  This removes the
  basis-choice burden and complements, rather than duplicates, the NeMoS
  bridge.
- **Placement:** `extras`. **Difficulty:** Moderate (variational GP).
- **Reference:** [Dowling, Zhao, Park, arXiv:2009.01362](https://arxiv.org/abs/2009.01362).

---

## Tier 4 — Niche / lower priority

- **GLM-Transformer (low-rank population coupling)** — scalable, partly
  interpretable coupling inference for large populations.
  [arXiv:2506.02263](https://arxiv.org/pdf/2506.02263).  `extras`; wait
  for code release.
- **Submillisecond functional-connectivity GLM (Laguerre basis)** —
  sub-bin-resolution coupling estimation.
  [arXiv:2510.20966](https://arxiv.org/abs/2510.20966).  `extras`; niche.

---

## Explicitly NOT recommended

- **LFADS / `lfads-torch`** — large research effort, black-box autoencoder;
  conflicts with nSTAT's interpretability posture and overlaps the
  Dynamax direction.  Point users at
  [`lfads-torch`](https://github.com/arsedler9/lfads-torch) in docs
  instead of bridging.
- **Plain PLDS-EM** — already covered by the Dynamax bridge
  (`fit_linear_gaussian_em` for KF_EM; the PP/hybrid trainers for the
  point-process variants).

---

## Suggested sequencing

Tiers 0.1, 0.2, 0.3 (plus the v0.4.2 follow-ups), 1.1, and 2.1 have all
shipped through v0.4.x.  The remaining sequence is:

1. **Tier 3.1 — CLDS** (Geadah NeurIPS 2025) — condition-dependent
   linear dynamics.  Gaussian observations are implemented; Poisson
   observations remain.
2. **Tier 3.2 — NPNR** (Bayesian nonparametric (non-)renewal point
   processes via variational GPs).  Strong complement to Tier 1.1's KS
   tests — directly characterises the rescaled-ISI structure that the
   KS tests only check.
3. **Tier 3.3 — GP-based GLM coupling/history filters** (nonparametric
   filter inference).
4. **Tier 4** items remain niche; pick up only on user demand.

Re-run this review annually or whenever a Tier-3 candidate ships a
maintained, license-clear Python implementation.

*All licenses must be verified against the LICENSE file before adding a
dependency — search-time metadata is not authoritative.*
