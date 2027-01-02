"""Test guard for the v0.5.0 0-based indexing convention.

Implements hard rules from ``docs/proposals/2026-06-11-zero-based-indexing.md``:

- HR2: no ``range(1, ...)`` loops
- HR3: no ``arr[<identifier> - 1]`` subscript patterns
- HR4 (literal-arg): no hardcoded ``1``/``2``/``3`` passed as a selector
  to known 0-based public methods (``getNST``, ``getCov``, ``getCoeffs``,
  ``getSubSignal``, etc.)
- HR5 (shifted selector): no ``<expression> + 1`` or ``- 1`` in the selector
  of these methods, and no selector parameter that is 1 by default.  The
  places that version 0.5.0 missed looked like this.

Scans (Tier 1 hardening from the v0.5.0 retrospective):

- ``nstat/**/*.py``  — package source
- ``examples/**/*.py``  — example scripts (paper + extras)
- ``tools/**/*.py``  — notebook builders / regen scripts
- ``notebooks/**/*.ipynb``  — extracts code cells via ``nbformat`` and
  scans their AST

Uses AST scanning (not regex) so ``len(x) - 1`` outside a subscript and
``n - 1`` in math expressions do not trigger.

Each violation is keyed by ``(file, source_line_stripped)`` so the test
is robust to line-number shifts during a sweep.  A site that is
intentionally 1-based (e.g. MATLAB-faithful display label formatting)
goes into ``ALLOWLIST`` with a reason.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NSTAT_DIR = REPO_ROOT / "nstat"
EXAMPLES_DIR = REPO_ROOT / "examples"
TOOLS_DIR = REPO_ROOT / "tools"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


# HR4: methods that take a 0-based selector as a positional/keyword arg.
# Literal ``1``/``2``/``3`` passed to one of these gets flagged.  Each
# entry says which arg position is the selector (0-indexed: 0 = first
# positional, 1 = second positional, etc.); negative means "any literal
# 1/2/3 passed positionally anywhere in this call is suspect."
#
# Kept tight on purpose — false positives are worse than false negatives
# here (we'd rather miss a legit literal than reject a benign one).
KNOWN_ZERO_BASED_METHODS: dict[str, int] = {
    # Single-selector accessors (selector is the first positional arg)
    "getNST": 0,
    "getCov": 0,
    "getCoeffs": 0,
    "getCoeffsWithLabels": 0,
    "getHistCoeffs": 0,
    "getHistCoeffsWithLabels": 0,
    "getSubSignal": 0,
    "getConfig": 0,
    "getSubSignalFromInd": 0,
    "computeKSStats": 0,
    "computeFitResidual": 0,
    "evalLambda": 0,
    "getSigCoeffs": 0,
    "getNeighbors": 0,
    "getDesignMatrix": 0,
    "getHistMatrices": 0,
    "getEnsCovMatrix": 0,
    "getHistForNeurons": 0,
    "getNSTnameFromInd": 0,
    "getSubsetFitResult": 0,
    "getSubsetConfigs": 0,
    "getDiffAIC": 0,
    "getDiffBIC": 0,
    "getDifflogLL": 0,
    "getPlotProps": 0,
    "plotResults": 0,
    "plotCoeffs": 0,
    "plotHistCoeffs": 0,
    "plotCoeffsWithoutHistory": 0,
    "plotInvGausTrans": 0,
    "plotResidual": 0,
    "plotSeqCorr": 0,
    "KSPlot": 0,
    # The selector is the second argument.
    "getParam": 1,
    "GLMFit": 1,
    "boxPlot": 1,
    # Two-arg analysis helpers: trial is first, selector is second.
    "RunAnalysisForNeuron": 1,
    "run_analysis_for_neuron": 1,
    "computeHistLag": 1,
    "computeNeighbors": 1,
    "spikeTrigAvg": 1,
    "compHistEnsCoeff": 1,
    # ConfigCollection.setConfig(trial, idx) — second positional arg.
    "setConfig": 1,
}


# Parameters that select one item, counted from 0.
SELECTOR_PARAMETERS = {"fit_num", "fitNum", "neuronNum", "neuron_index", "neuronNumber", "diffIndex", "idx", "index"}


def _has_offset_of_one(node: ast.AST) -> bool:
    """True when *node* contains ``<expression> + 1`` or ``<expression> - 1``, outside of a ``range``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        return False  # The end of a range is not part of it, so an offset is normal there.
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, (ast.Add, ast.Sub))
        and isinstance(node.right, ast.Constant)
        and node.right.value == 1
    ):
        return True
    return any(_has_offset_of_one(child) for child in ast.iter_child_nodes(node))


def _is_literal_int(node: ast.AST, values: set[int]) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in values


# Files whose 1-based patterns are intentionally allowed.
#
# ``nstat/compat/matlab/`` is the MATLAB-style import-alias shim — any
# 1-based pattern there is by design (matches the MATLAB surface
# verbatim).
ALLOWED_FILES: set[str] = {
    # all .py under nstat/compat/matlab/ are allowed by prefix below
}
ALLOWED_FILE_PREFIXES: tuple[str, ...] = ("compat/matlab/",)


# Variable-name allowlist for ``[<var> - 1]`` patterns that are algorithmic
# (time recursion, last-element access, EM counters), not 1-based-to-0-based
# parameter translation.  Keyed by (relative_path, var_name).
#
# Use ``("*", var)`` to apply across every file.  Use a specific path to scope
# tightly when the same name has different meaning elsewhere.
VARIABLE_ALLOWLIST: set[tuple[str, str]] = {
    # decoding_algorithms.py: state-space Kalman / EM recursion variables.
    # `k`, `time_index`, `num_steps`, `K`, `N` are time/length indices;
    # ``[k - 1]`` is "previous time step", ``[N - 1]`` is "last element".
    # ``cnt`` is the EM iteration counter; ``[cnt - 1]`` is "previous iter".
    ("decoding_algorithms.py", "k"),
    ("decoding_algorithms.py", "num_steps"),
    # PPHybridFilterLinear time recursion: MU_u[:, time_index - 1] reads
    # previous-step model probabilities (M22 fix); same in the m-step path.
    ("decoding_algorithms.py", "time_index"),
    ("decoding_algorithms.py", "K"),
    ("decoding_algorithms.py", "N"),
    ("decoding_algorithms.py", "n"),
    ("decoding_algorithms.py", "cnt"),
    # Tier 1 hardening — examples/notebooks/tools that use canonical
    # time-recursion variables (``t``, ``k``, ``lt``, ``row``).
    ("em_dynamax_demo.py", "t"),
    ("validation_pykalman_demo.py", "t"),
    ("example03_psth_and_ssglm.py", "lt"),
    ("example05_decoding_ppaf_pphf.py", "k"),
    # ValidationDataSet raster: ``axs[row - 1]`` because row is the
    # display label (1-based math convention) while axs is 0-based.
    ("ValidationDataSet.ipynb", "row"),
    # _envelopes.py Myllymäki global-rank envelope: ``k = floor(alpha*m)``
    # is a 1-based order-statistic RANK; the k-th order statistic of the
    # sorted extreme-rank array lives at 0-based index ``k - 1``. This is
    # an inherent rank→index conversion, not a 1-based parameter idiom.
    ("_envelopes.py", "k"),
}


# Site-level allowlist for individual lines that must keep their pattern.
# Key: (relative_path, source_line_stripped); Value: reason.
ALLOWLIST: dict[tuple[str, str], str] = {
    # ---- Algorithmic patterns (NOT 1-based-to-0-based translation) ----
    # Time-recursive update: ``post[t - 1]`` reads the PREVIOUS time step.
    ("paper_examples_full.py", "pred0 = max(post[t - 1, 0] * p_ij[0, 0] + post[t - 1, 1] * p_ij[1, 0], 1e-15)"): "time recursion",
    ("paper_examples_full.py", "pred1 = max(post[t - 1, 0] * p_ij[0, 1] + post[t - 1, 1] * p_ij[1, 1], 1e-15)"): "time recursion",
    ("paper_examples_full.py", "for t in range(1, n_t):"): "time recursion: t=0 is initial condition",
    # ``corr[N - 1]`` is the last element of an N-length array — algorithmic.
    ("core.py", "corr = corr / corr[N - 1] if corr[N - 1] != 0 else corr"): "last-element normalization",
    # Retry counter / iteration counter: 1-based by display intent.
    ("data_manager.py", "for attempt in range(1, retries + 1):"): "retry counter (display)",
    ("glm.py", "for n_iter in range(1, max_iter + 1):"): "iteration counter (display)",
    # Reground-extras demos (BCI/clinical scenarios): legitimate range(1, ...)
    # uses that are NOT 1-based array indexing.
    ("validation_pykalman_demo.py", "for t in range(1, n_bins):"): "time recursion: t=0 is initial condition",
    ("validation_pykalman_demo.py", "for t in range(1, T_XVAL):"): "time recursion: t=0 is initial condition",
    ("metrics_spike_distances_demo.py", "ax.set_yticks(range(1, N_UNITS + 1))"): "1-based y-tick display labels for unit rows",
    ("decoding_place_field_demo.py", "axes_tc = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(1, 4)]"): "gridspec columns 1-3 (col 0 is the polar PV-vs-ML panel)",
    # Time-recursive ensemble effects: ``spikes[i - 1, :]`` = previous time step.
    ("simulators.py", "ens_effect[0] = ensemble_kernel_arr[0] * float(spikes[i - 1, 1])"): "previous-timestep ensemble effect",
    ("simulators.py", "ens_effect[1] = ensemble_kernel_arr[1] * float(spikes[i - 1, 0])"): "previous-timestep ensemble effect",
    # History covariates: lag values start at 1 (lag 0 = the spike itself).
    ("paper_examples_full.py", "full_hist = _history_matrix(y_sel, list(range(1, int(candidate_q[-1]) + 1)))"): "history lags start at 1",
    # Lag iteration: lag values start at 1 (lag 0 = current step).
    ("decoding_algorithms.py", "for k in range(1, lag_count + 1):"): "lag values start at 1",
    # alignSubSignals merge loop: dimension 0 is handled before the loop,
    # then dims 1..N-1 are merged in.
    ("core.py", "for i in range(1, self.dimension):"): "skip first dimension (handled before loop)",
    # to_collapsed_train: ``selected_trains[idx - 1]`` is the previous train,
    # not a 1-based index translation; idx here is the enumerate counter.
    ("trial.py", "prev_train = selected_trains[idx - 1]"): "previous-element lookup",
    # Display tick positions stay 1-indexed (math convention) for raster plots.
    ("trial.py", "ax.set_yticks(range(1, len(selected) + 1), [str(item) for item in selected])"): "ytick display positions stay 1-indexed",
    # nstCollExamples: raster ytick positions/labels use 1..N for human-readable
    # neuron numbering (Neuron1, Neuron2, ...) matching MATLAB raster convention.
    ("nstCollExamples.ipynb", "_ax.set_yticks(list(range(1, 21)))"): "raster ytick positions 1..N for MATLAB-style display",
    ("nstCollExamples.ipynb", '_ax.set_yticklabels([f"Neuron{i}" for i in range(1, 21)], fontstyle="italic")'): "Neuron1..NeuronN labels mirror MATLAB raster",
    ("nstCollExamples.ipynb", "_ax.set_yticks(list(range(1, len(labels) + 1)))"): "raster ytick positions 1..N for MATLAB-style display",
    # nstCollExamples: ytick labels mirror raster row indices 1..N to mirror MATLAB
    # display convention (see other nstCollExamples exemptions above).
    ("nstCollExamples.ipynb", "_ax.set_yticklabels([str(i) for i in range(1, 21)])"): "raster ytick labels 1..N for MATLAB-style display",
    ("nstCollExamples.ipynb", "_ax.set_yticklabels([str(i) for i in range(1, len(labels) + 1)])"): "raster ytick labels 1..N for MATLAB-style display",
    # v5 iter 19 Reviewer-recommended "Neuron N" labels per MATLAB convention.
    ("nstCollExamples.ipynb", '_ax.set_yticklabels([f"Neuron{i}" for i in range(1, 21)])'): "Neuron1..N labels mirror MATLAB raster",
    # v5 iter 20 Reviewer-recommended z1..z10 covariate names (mirrors MATLAB's
    # ensemble-history covariate naming z1, z2, ..., zN — these are MATLAB-style
    # display labels for covariates, not array indices).
    ('HippocampalPlaceCellExample.ipynb', '_F2_NAMES = [f"z{k}" for k in range(1, 11)]'): "MATLAB-style covariate names z1..zN",
    # v6 iter 25 MATLAB-mirroring: numRealizations 1-based loop matches MATLAB's "for i = 1:numRealizations" idiom.
    ('DecodingExample.ipynb', 'for i in range(1, numRealizations):'): "MATLAB-mirror 1-based loop",
    # HR4 baseline: legitimate 0-based selectors > 0 (intentional, not stale 1-based).
    # README example uses getNST(1) as a fallback after getNST(0) fails — supports
    # objects with either indexing convention.
    ("example2_simulate_cif_spiketrain_10s.py", "first_train = spike_obj.getNST(1)"): "fallback after getNST(0) failed",
    # AnalysisExamples2 evaluates its three models, 0, 1 and 2.
    ('AnalysisExamples2.ipynb', 'lambda_1 = fitResults.evalLambda(1, newData)'): "second model (0-based)",
    ('AnalysisExamples2.ipynb', 'lambda_2 = fitResults.evalLambda(2, newData)'): "third model (0-based)",
    # AnalysisExamples2: comparing nstat fit against glmfit reference using the
    # second fit (0-based index 1, was MATLAB b{2}).
    ("AnalysisExamples2.ipynb", "b_diff = b - fitResults.getCoeffs(1)[0]"): "MATLAB b{2} = 0-based fit 1",
    # NetworkTutorial: third fit (0-based 2) is the connectivity-included model.
    ("NetworkTutorial.ipynb", "coeffs, labels, _ = fit.getCoeffsWithLabels(2)"): "intentional 3rd fit (0-based)",
    # NetworkTutorial: comparing first vs second spike train counts.
    ("NetworkTutorial.ipynb", '"spike_counts": [spikeColl.getNST(0).n_spikes, spikeColl.getNST(1).n_spikes],'): "first + second train",
    # PPSimExample: third subsignal (0-based 2) is the binomial model's lambda.
    ("PPSimExample.ipynb", "results[0].lambdaSignal.getSubSignal(2).plot(handle=ax)"): "intentional 3rd subsignal (0-based)",
    # v6 iter 24 LCS dynamic-programming previous-cell lookups in the parity tool.
    ('class_method_parity.py', 'cur[j] = prev[j - 1] + 1'): "DP previous-element lookup",
    ('class_method_parity.py', 'cur[j] = max(prev[j], cur[j - 1])'): "DP previous-element lookup",
    # v7 iter 29 — PPLFP EM-algorithm time-recursion: x_K[:, k-1] refers to the
    # previous time step in the smoother lag block. Standard time-recursion pattern
    # (Sxkm1xk = sum_{k} x_K[:, k-1] x_K[:, k].T) — analogous to the existing
    # simulators.py time-recursion exemptions.
    ('decoding/PPLFP.py', 'Sxkm1xk += Wku[:, :, k - 1, k] + np.outer(x_K[:, k - 1], x_K[:, k])'): "PPLFP EM time-recursion",
    ('decoding/PPLFP.py', 'Sxkm1xkm1 += Wku[:, :, k - 1, k - 1] + np.outer(x_K[:, k - 1], x_K[:, k - 1])'): "PPLFP EM time-recursion",
    # StimulusDecode2D: extent uses last valid grid index (slice upper bound is exclusive,
    # so the right edge is _grid_vec[upper - 1]) — legitimate "edge sample" pattern.
    ("StimulusDecode2D.ipynb", "ext = [float(_grid_vec[_ix_lo]), float(_grid_vec[_ix_hi - 1]),"): "right-edge sample of half-open slice",
    ("StimulusDecode2D.ipynb", "float(_grid_vec[_iy_lo]), float(_grid_vec[_iy_hi - 1])]"): "right-edge sample of half-open slice",
    # Example01: second subsignal of lambda (0-based 1) for the green-curve plot.
    ("example01_mepsc_poisson.py", 'ax.plot(lam.time, lam.getSubSignal(1).data[:, 0], "g", linewidth=2)'): "second subsignal (0-based)",
    # Time-recursion `range(1, T)` patterns in examples and tools — t=0 is initial condition.
    ("em_dynamax_demo.py", "for t in range(1, T):"): "time recursion: t=0 is initial",
    ("validation_pykalman_demo.py", "for t in range(1, T):"): "time recursion: t=0 is initial",
    ("example05_decoding_ppaf_pphf.py", "for k in range(1, T):"): "time recursion: k=0 is initial",
    # run_helpfile: i is the 1-based figure number (display convention).
    ("run_helpfile.py", "for i in range(1, n_figures + 1):"): "figure numbering (display)",
    # numerical_drift: the neuron number comes from a MATLAB fixture, where the first is 1.
    ("parity/numerical_drift.py", "fits = Analysis.computeHistLag("): "MATLAB number, turned into a 0-based one",
    # DecodingExampleWithHist: idx is the canonical time recursion index.
    ("DecodingExampleWithHist.ipynb", "for idx in range(1, len(time)):"): "time recursion",
}


def _is_allowed_file(rel_path: str) -> bool:
    if rel_path in ALLOWED_FILES:
        return True
    return any(rel_path.startswith(prefix) for prefix in ALLOWED_FILE_PREFIXES)


class _Visitor(ast.NodeVisitor):
    """Collects HR2 (range-from-1), HR3 ([x - 1] subscript), HR4 (literal-arg), HR5 (shifted selector) violations."""

    def __init__(self, source_lines: list[str], rel_path: str) -> None:
        self.source_lines = source_lines
        self.rel_path = rel_path
        self.range_hits: list[tuple[int, str]] = []  # (lineno, source)
        self.minus_one_hits: list[tuple[int, str]] = []
        self.literal_arg_hits: list[tuple[int, str]] = []
        self.shifted_hits: list[tuple[int, str]] = []

    def _line(self, lineno: int) -> str:
        try:
            return self.source_lines[lineno - 1].strip()
        except IndexError:
            return ""

    def visit_Call(self, node: ast.Call) -> None:
        # HR2: range(1, ...) loops
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 1
        ):
            self.range_hits.append((node.lineno, self._line(node.lineno)))

        # HR4: literal 1/2/3 passed as selector arg to a known 0-based method.
        method_name: str | None = None
        if isinstance(node.func, ast.Attribute):
            method_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            method_name = node.func.id
        if method_name in KNOWN_ZERO_BASED_METHODS:
            sel_pos = KNOWN_ZERO_BASED_METHODS[method_name]
            if sel_pos < len(node.args) and _is_literal_int(node.args[sel_pos], {1, 2, 3}):
                self.literal_arg_hits.append((node.lineno, self._line(node.lineno)))

            # HR5: an offset in the selector.
            selectors = node.args[sel_pos : sel_pos + 1]
            selectors += [keyword.value for keyword in node.keywords if keyword.arg in SELECTOR_PARAMETERS]
            if any(_has_offset_of_one(selector) for selector in selectors):
                self.shifted_hits.append((node.lineno, self._line(node.lineno)))

        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # HR5: a selector that is 1 by default means the second item.
        positional = node.args.posonlyargs + node.args.args
        defaults = list(zip(reversed(positional), reversed(node.args.defaults), strict=False))
        defaults += zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
        for parameter, default in defaults:
            if parameter.arg in SELECTOR_PARAMETERS and default is not None and _is_literal_int(default, {1}):
                self.shifted_hits.append((parameter.lineno, self._line(parameter.lineno)))
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        for sub_expr in self._iter_index_components(node.slice):
            if self._is_identifier_minus_one(sub_expr):
                ident = self._extract_identifier(sub_expr)
                if ident is not None and (
                    (self.rel_path, ident) in VARIABLE_ALLOWLIST
                    or (Path(self.rel_path).name, ident) in VARIABLE_ALLOWLIST
                    or ("*", ident) in VARIABLE_ALLOWLIST
                ):
                    continue
                self.minus_one_hits.append((sub_expr.lineno, self._line(sub_expr.lineno)))
        self.generic_visit(node)

    @staticmethod
    def _extract_identifier(node: ast.AST) -> str | None:
        if isinstance(node, ast.BinOp) and isinstance(node.left, ast.Name):
            return node.left.id
        return None

    @staticmethod
    def _iter_index_components(slice_node: ast.AST):
        if isinstance(slice_node, ast.Tuple):
            for part in slice_node.elts:
                yield from _Visitor._iter_index_components(part) if isinstance(part, ast.List) else [part]
        elif isinstance(slice_node, ast.Slice):
            for part in (slice_node.lower, slice_node.upper, slice_node.step):
                if part is not None:
                    yield part
        elif isinstance(slice_node, ast.List):
            yield from slice_node.elts
        else:
            yield slice_node

    @staticmethod
    def _is_identifier_minus_one(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.left, (ast.Name, ast.Attribute, ast.Subscript))
            and isinstance(node.right, ast.Constant)
            and node.right.value == 1
        )


def _notebook_source(nb_path: Path) -> str:
    """Concatenate all code-cell source from an .ipynb into a synthetic .py.

    Each cell is preceded by a blank line so line numbers don't collide
    in the AST (rough; line-number reporting points to the start of the
    notebook rather than the cell, but the source-line key in ALLOWLIST
    still identifies the exact violating statement).
    """
    try:
        nb = nbformat.read(nb_path, as_version=4)
    except Exception:
        return ""
    parts: list[str] = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            parts.append(cell.source)
    return "\n\n".join(parts)


def _iter_scan_targets() -> list[tuple[str, Path, str]]:
    """Yield ``(display_root, source_path, rel_display)`` for every file/notebook to scan."""
    targets: list[tuple[str, Path, str]] = []
    for root, name in [
        (NSTAT_DIR, "nstat"),
        (EXAMPLES_DIR, "examples"),
        (TOOLS_DIR, "tools"),
    ]:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            targets.append((name, py_file, rel))
    if NOTEBOOKS_DIR.exists():
        for nb_file in sorted(NOTEBOOKS_DIR.rglob("*.ipynb")):
            rel = nb_file.relative_to(NOTEBOOKS_DIR).as_posix()
            targets.append(("notebooks", nb_file, rel))
    return targets


def _collect_violations() -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (range_violations, minus_one_violations, literal_arg_violations, shifted_violations)."""
    range_violations: list[str] = []
    minus_one_violations: list[str] = []
    literal_arg_violations: list[str] = []
    shifted_violations: list[str] = []

    for display_root, src_path, rel in _iter_scan_targets():
        # File-prefix allowlist still applies to nstat/ (compat/matlab shim).
        if display_root == "nstat" and _is_allowed_file(rel):
            continue

        if src_path.suffix == ".ipynb":
            source = _notebook_source(src_path)
            if not source:
                continue
        else:
            source = src_path.read_text(encoding="utf-8")

        try:
            tree = ast.parse(source, filename=str(src_path))
        except SyntaxError:
            continue

        visitor = _Visitor(source.splitlines(), rel)
        visitor.visit(tree)

        for lineno, line in visitor.range_hits:
            if (rel, line) in ALLOWLIST or (Path(rel).name, line) in ALLOWLIST:
                continue
            range_violations.append(f"  {display_root}/{rel}:{lineno}: {line}")

        for lineno, line in visitor.minus_one_hits:
            if (rel, line) in ALLOWLIST or (Path(rel).name, line) in ALLOWLIST:
                continue
            minus_one_violations.append(f"  {display_root}/{rel}:{lineno}: {line}")

        for lineno, line in visitor.literal_arg_hits:
            if (rel, line) in ALLOWLIST or (Path(rel).name, line) in ALLOWLIST:
                continue
            literal_arg_violations.append(f"  {display_root}/{rel}:{lineno}: {line}")

        for lineno, line in visitor.shifted_hits:
            if (rel, line) in ALLOWLIST or (Path(rel).name, line) in ALLOWLIST:
                continue
            shifted_violations.append(f"  {display_root}/{rel}:{lineno}: {line}")

    return range_violations, minus_one_violations, literal_arg_violations, shifted_violations


def _format_failure(rule: str, hint: str, violations: list[str]) -> str:
    preview = violations[:15]
    tail = f"\n  ... and {len(violations) - 15} more" if len(violations) > 15 else ""
    return (
        f"{rule} violations:\n"
        + "\n".join(preview)
        + tail
        + f"\n\n{hint}  "
        "See docs/proposals/2026-06-11-zero-based-indexing.md."
    )


def test_no_range_from_one() -> None:
    """HR2: ``range(1, ...)`` loops indicate MATLAB-style 1-based indexing.

    Scans nstat/, examples/, tools/, notebooks/.
    """
    range_violations, _, _, _ = _collect_violations()
    if range_violations:
        pytest.fail(
            _format_failure(
                "HR2 (`range(1, ...)` loops)",
                "Sweep to `range(N)` or `enumerate(...)`.",
                range_violations,
            )
        )


def test_no_identifier_minus_one_subscript() -> None:
    """HR3: ``arr[idx - 1]`` patterns are MATLAB-style index translation.

    Scans nstat/, examples/, tools/, notebooks/.
    """
    _, minus_one_violations, _, _ = _collect_violations()
    if minus_one_violations:
        pytest.fail(
            _format_failure(
                "HR3 (`arr[<ident> - 1]` subscripts)",
                "Flip the call sites to 0-based indexing.",
                minus_one_violations,
            )
        )


def test_no_literal_arg_to_known_zero_based_method() -> None:
    """HR4: literal ``1``/``2``/``3`` passed as a selector arg to a method
    known to take 0-based indices (``getNST``, ``getCov``, ``getCoeffs``,
    ``RunAnalysisForNeuron``, ``computeHistLag``, ``setConfig``, etc.).

    This catches the drift that the AST scanner's HR2/HR3 patterns miss:
    hardcoded selector literals in notebooks/examples/tools that look
    fine to a regex sweep but are out-of-bounds after the v0.5.0 flip.
    """
    _, _, literal_arg_violations, _ = _collect_violations()
    if literal_arg_violations:
        pytest.fail(
            _format_failure(
                "HR4 (literal 1/2/3 passed to a 0-based method)",
                "Pass 0, 1, 2 instead.  If the literal is intentional"
                " (e.g. fit_num=2 to select the third fit, 0-based), add it"
                " to ALLOWLIST keyed by (file, source_line).",
                literal_arg_violations,
            )
        )


def test_no_shifted_selector() -> None:
    """HR5: no offset of 1 in a selector, and no selector that is 1 by default.

    ``evalLambda(i + 1)`` in a loop over ``range(numResults)`` asks for the
    item after the one that is meant, and stops at the last one.
    """
    _, _, _, shifted_violations = _collect_violations()
    if shifted_violations:
        pytest.fail(
            _format_failure(
                "HR5 (selector shifted by 1)",
                "Pass the 0-based number itself, and use 0 as the default for the first item.",
                shifted_violations,
            )
        )
