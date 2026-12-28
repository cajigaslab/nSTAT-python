"""PPAF and PPHF decoders against MATLAB on models the older fixtures leave out.

Gold: ``tests/parity/fixtures/matlab_gold/point_process_decoders.mat``, written
by ``tools/parity/matlab/capture_point_process_decoders.m``, which describes the
cases.  Each group holds a fault that the older fixtures did not show:

* ``reach``: six states of very different scale.  The covariance prediction was
  skipped for such models (v0.5.6 to v0.6.1).
* ``goal``, ``goalvar``, ``goalone``, ``placegoal``: a target for the last step.
  The pull toward the target counted twice, in MATLAB as well, and
  ``PPHybridFilter`` ignored the target.
* ``place``, ``placebin``, ``hist``: CIF objects whose log-intensity is curved.
  The curvature counted in every bin instead of once per spike.
* ``burst``: a bin in which the likelihood of every hybrid model underflows.
  The hybrid filters returned zeros from there on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from nstat import CIF, History, nspikeTrain
from nstat.decoding_algorithms import DecodingAlgorithms as Decoders

FIXTURE = Path(__file__).parent / "parity" / "fixtures" / "matlab_gold" / "point_process_decoders.mat"
VECTORS = {"mu", "x0", "yT", "Mu0", "windowTimes"}
HYBRID_OUTPUTS = ("S", "X", "W", "MU", "pN")
ADAPTIVE_OUTPUTS = ("x_p", "W_p", "x_u", "W_u")


@pytest.fixture(scope="module")
def gold():
    raw = loadmat(FIXTURE)

    def case(name: str) -> dict:
        fields = {k.removeprefix(f"{name}_"): v for k, v in raw.items() if k.startswith(f"{name}_")}
        for key, value in fields.items():
            if key == "fitType":
                fields[key] = str(value[0])
            elif key in VECTORS:
                fields[key] = value.ravel()
            elif value.shape == (1, 1):
                fields[key] = value.item()
        return fields

    return case


def _check(case: dict, decoder: str, outputs: tuple[str, ...], results: tuple) -> None:
    """Every entry agrees to 1e-9 of its largest value over time."""
    for name, got in zip(outputs, results):
        want = np.atleast_2d(case[f"{decoder}_{name}"])
        largest = np.abs(want).max(axis=-1, keepdims=True)
        error = np.abs(np.atleast_2d(got) - want) / np.where(largest > 0, largest, 1.0)
        assert error.max() < 1e-9, f"{decoder} {name}: relative error {error.max():.1e}"


def _check_adaptive(case, decoder, results):
    _check(case, decoder, ADAPTIVE_OUTPUTS, results[:4])


def _check_hybrid(case, decoder, results):
    S, X, W, MU, _, _, pN = results
    _check(case, decoder, HYBRID_OUTPUTS, (S, X, W, MU, pN))


def _log_linear_cells(c):
    names = [f"x{i}" for i in range(c["beta"].shape[0])]
    return [CIF([mu, *beta], ["1", *names], names, c["fitType"]) for mu, beta in zip(c["mu"], c["beta"].T)]


def _place_cells(b, fit_type):
    return [CIF(row, ["1", "x", "y", "x^2", "y^2", "x*y"], ["x", "y"], fit_type) for row in b]


def _linear_terms(c):
    return c["mu"], c["beta"], c["fitType"], c["delta"]


def test_states_of_different_scale(gold):
    c = gold("reach")
    prior = (c["x0"], c["Pi0"])
    _check_adaptive(
        c, "pdfl", Decoders.PPDecodeFilterLinear(c["A"], c["Q"], c["dN"], *_linear_terms(c), None, None, *prior)
    )
    _check_adaptive(
        c, "fis",
        Decoders.PP_fixedIntervalSmoother(c["A"], c["Q"], c["dN"], c["lags"], *_linear_terms(c), None, None, *prior),
    )
    cells = _log_linear_cells(c)
    _check_adaptive(c, "pdf", Decoders.PPDecodeFilter(c["A"], c["Q"], c["Pi0"], c["dN"], cells, c["delta"], *prior))
    _check_hybrid(c, "hfl", Decoders.PPHybridFilterLinear(
        [c["A_hold"], c["A"]], [c["Q_hold"], c["Q"]], c["p_ij"], c["Mu0"], c["dN"],
        c["mu"], [c["beta"][:2], c["beta"]], c["fitType"], c["delta"], None, None,
        [c["x0"][:2], c["x0"]], [c["Pi0"][:2, :2], c["Pi0"]],
    ))
    _check_hybrid(c, "hf", Decoders.PPHybridFilter(
        [c["A_slow"], c["A"]], [c["Q_slow"], c["Q"]], c["p_ij"], c["Mu0"], c["dN"], cells, c["delta"],
        [c["x0"]] * 2, [c["Pi0"]] * 2,
    ))


def _hybrid_toward_target(c, yT, PiT):
    models = [c["A"], c["A2"]], [c["Q"], c["Q2"]], c["p_ij"], c["Mu0"], c["dN"]
    prior = [c["x0"]] * 2, [c["Pi0"]] * 2
    return {
        "hfl": Decoders.PPHybridFilterLinear(*models, *_linear_terms(c), None, None, *prior, yT, PiT),
        "hf": Decoders.PPHybridFilter(*models, _log_linear_cells(c), c["delta"], *prior, yT, PiT),
    }


@pytest.mark.parametrize("name", ["goal", "goalvar"], ids=["constant-model", "time-varying-model"])
def test_reach_target(gold, name):
    c = gold(name)
    target = (c["x0"], c["Pi0"], c["yT"], c["PiT"])
    _check_adaptive(
        c, "pdfl", Decoders.PPDecodeFilterLinear(c["A"], c["Q"], c["dN"], *_linear_terms(c), None, None, *target)
    )
    _check_adaptive(
        c, "pdf", Decoders.PPDecodeFilter(c["A"], c["Q"], c["Pi0"], c["dN"], _log_linear_cells(c), c["delta"], *target)
    )
    for decoder, results in _hybrid_toward_target(c, [c["yT"]] * 2, [c["PiT"]] * 2).items():
        _check_hybrid(c, decoder, results)


def test_reach_target_for_one_hybrid_model(gold):
    c = gold("goal")
    for decoder, results in _hybrid_toward_target(c, [None, c["yT"]], [None, c["PiT"]]).items():
        _check_hybrid(gold("goalone"), decoder, results)


@pytest.mark.parametrize("name", ["place", "placebin", "placegoal"])
def test_place_fields(gold, name):
    model = gold("place")
    c = {**model, **gold(name)}
    cells = _place_cells(c["b"], "binomial" if name == "placebin" else "poisson")
    target = (c["yT"], c["PiT"]) if name == "placegoal" else ()
    _check_adaptive(c, "pdf", Decoders.PPDecodeFilter(
        c["A"], c["Q"], c["Pi0"], c["dN"], cells, c["delta"], c["x0"], c["Pi0"], *target
    ))
    _check_hybrid(c, "hf", Decoders.PPHybridFilter(
        [c["A"]] * 2, [c["Q_slow"], c["Q"]], c["p_ij"], c["Mu0"], c["dN"], cells, c["delta"],
        [c["x0"]] * 2, [c["Pi0"]] * 2, *([t] * 2 for t in target),
    ))


def test_bin_in_which_every_likelihood_underflows(gold):
    c = gold("burst")
    models = [c["A"]] * 2, [c["Q"], c["Q2"]], c["p_ij"], c["Mu0"], c["dN"]
    prior = [c["x0"]] * 2, [c["Pi0"]] * 2
    _check_hybrid(c, "hfl", Decoders.PPHybridFilterLinear(*models, *_linear_terms(c), None, None, *prior))
    _check_hybrid(c, "hf", Decoders.PPHybridFilter(*models, _log_linear_cells(c), c["delta"], *prior))


def test_spike_history_in_cif_objects(gold):
    c = gold("hist")
    dt, end = c["delta"], (c["dN"].shape[1] - 1) * c["delta"]
    cells = []
    for mu, beta, gamma, spikes in zip(c["mu"], c["beta"].T, c["gamma"].T, c["dN"]):
        nst = nspikeTrain(np.flatnonzero(spikes) * dt, minTime=0.0, maxTime=end, makePlots=-1).resample(1 / dt)
        cells.append(CIF(
            [mu, *beta], ["1", "x", "v"], ["x", "v"], c["fitType"],
            histCoeffs=gamma, historyObj=History(c["windowTimes"]), nst=nst,
        ))
    _check_adaptive(c, "pdf", Decoders.PPDecodeFilter(c["A"], c["Q"], c["Pi0"], c["dN"], cells, dt, c["x0"], c["Pi0"]))
    _check_adaptive(c, "pdfl", Decoders.PPDecodeFilterLinear(
        c["A"], c["Q"], c["dN"], *_linear_terms(c), c["gamma"], c["windowTimes"], c["x0"], c["Pi0"]
    ))
    _check_hybrid(c, "hf", Decoders.PPHybridFilter(
        [c["A"]] * 2, [c["Q"], c["Q2"]], c["p_ij"], c["Mu0"], c["dN"], cells, dt, [c["x0"]] * 2, [c["Pi0"]] * 2
    ))
