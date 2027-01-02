"""Selectors count from 0 everywhere: the first item is number 0.

Version 0.5.0 changed the numbering of signals, neurons, models and
configurations from MATLAB's (the first is 1) to Python's (the first is 0).
The functions tested here still added or subtracted 1 inside, or still had 1
as the default for "the first": they stopped with an error or used the item
next to the one that was asked for.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from nstat import (
    Analysis,
    ConfigColl,
    Covariate,
    CovColl,
    Signal,
    Trial,
    TrialConfig,
    nspikeTrain,
    nstColl,
)
from nstat.confidence_interval import ConfidenceInterval
from nstat.core import SignalObj
from nstat.fit import FitResSummary

TIME = np.arange(50) * 0.01
WAVE = np.sin(2.0 * np.pi * TIME)


def _covariate(name: str, columns: list[np.ndarray], band: bool) -> Covariate:
    data = np.column_stack(columns)
    cov = Covariate(TIME, data, name, "time", "s", "", [f"{name}{k}" for k in range(data.shape[1])])
    if band:
        cov.setConfInterval([ConfidenceInterval(TIME, np.column_stack([c - 1.0, c + 2.0])) for c in columns])
    return cov


@pytest.mark.parametrize("outlier", [0, 2, 4])
def test_signals_within_n_std_are_the_ones_without_the_outlier(outlier: int) -> None:
    data = WAVE[:, None] + 0.01 * np.random.default_rng(0).standard_normal((TIME.size, 5))
    data[:, outlier] += 5.0
    signal = SignalObj(TIME, data, "s", "time", "s", "", [f"c{k}" for k in range(5)])
    kept, index = signal.getSubSignalsWithinNStd(1.5)
    expected = [k for k in range(5) if k != outlier]
    np.testing.assert_array_equal(index, expected)
    assert kept.dataLabels == [f"c{k}" for k in expected]
    np.testing.assert_array_equal(kept.data, data[:, expected])


@pytest.mark.parametrize("band_on_first", [True, False])
@pytest.mark.parametrize("operation", ["add", "subtract"])
def test_band_moves_with_the_sum_of_two_covariates(operation: str, band_on_first: bool) -> None:
    first = _covariate("a", [WAVE, 2.0 * WAVE], band_on_first)
    second = _covariate("b", [np.full(TIME.size, 3.0), TIME], not band_on_first)
    result = first + second if operation == "add" else first - second
    below, above = (1.0, 2.0) if operation == "add" or band_on_first else (2.0, 1.0)
    for k in range(2):
        np.testing.assert_allclose(result.ci[k].bounds[:, 0], result.data[:, k] - below, atol=1e-12)
        np.testing.assert_allclose(result.ci[k].bounds[:, 1], result.data[:, k] + above, atol=1e-12)


def test_plot_style_is_set_and_cleared_for_the_named_dimension() -> None:
    signal = SignalObj(TIME, np.column_stack([WAVE] * 3), "s", "time", "s", "", ["a", "b", "c"])
    signal.setPlotProps("r", 0)
    assert signal.plotProps == ["r", None, None]
    assert signal.getPlotProps(0) == "r"
    signal.setPlotProps(["r", "g", "b"])
    signal.clearPlotProps(2)
    assert signal.plotProps == ["r", "g", None]


def test_sub_signal_returns_the_named_channel() -> None:
    signal = Signal(TIME, np.column_stack([WAVE, 2.0 * WAVE, 3.0 * WAVE]), "s", "time", "s", "", ["a", "b", "c"])
    for k, label in enumerate(("a", "b", "c")):
        channel = signal.sub_signal(k)
        assert channel.dataLabels == [label]
        np.testing.assert_array_equal(channel.data[:, 0], (k + 1) * WAVE)


@pytest.fixture(scope="module")
def two_neurons() -> Trial:
    rng = np.random.default_rng(1)
    dt = 0.001
    time = np.arange(8000) * dt
    stimulus = np.sin(2.0 * np.pi * time)
    spikes = [
        nspikeTrain(time[rng.random(time.size) < dt * np.exp(b0 + b1 * stimulus)], name, 1.0 / dt, 0.0, time[-1], makePlots=-1)
        for name, b0, b1 in (("1", 3.5, 1.0), ("2", 3.0, -1.0))
    ]
    covariates = [
        Covariate(time, np.ones(time.size), "Baseline", "time", "s", "", ["mu"]),
        Covariate(time, stimulus, "Stimulus", "time", "s", "", ["stim"]),
    ]
    return Trial(nstColl(spikes), CovColl(covariates))


CONFIGS = ConfigColl([
    TrialConfig([["Baseline", "mu"]], 1000, [], name="constant"),
    TrialConfig([["Baseline", "mu"], ["Stimulus", "stim"]], 1000, [], name="stimulus"),
])


def test_each_model_is_evaluated_on_the_validation_data(two_neurons: Trial) -> None:
    two_neurons.setTrialPartition([0.0, 5.0, 8.0])
    try:
        fit = Analysis.RunAnalysisForNeuron(two_neurons, 0, CONFIGS, 0)
    finally:
        two_neurons.setTrialPartition([])
    assert [x.shape[1] for x in fit.XvalData] == [1, 2]
    rate, log_likelihood = fit.computeValLambda()
    for k in range(2):
        np.testing.assert_allclose(rate.data[:, k], 1000.0 * np.exp(fit.XvalData[k] @ fit.b[k]), rtol=1e-12)
    assert log_likelihood[1] > log_likelihood[0]


def test_legend_of_the_coefficient_plot_names_each_model(two_neurons: Trial) -> None:
    fit = Analysis.RunAnalysisForNeuron(two_neurons, 0, CONFIGS, 0)
    fig, ax = plt.subplots()
    fit.plotCoeffs([0, 1], handle=ax)
    names = [text.get_text() for text in ax.get_legend().get_texts()]
    plt.close(fig)
    assert names == ["constant", "stimulus"]


def test_differences_between_models_are_relative_to_the_named_model(two_neurons: Trial) -> None:
    summary = FitResSummary(Analysis.RunAnalysisForAllNeurons(two_neurons, CONFIGS, 0))
    for difference, values in (
        (summary.getDiffAIC, summary.AIC),
        (summary.getDiffBIC, summary.BIC),
        (summary.getDifflogLL, summary.logLL),
    ):
        np.testing.assert_allclose(difference(), values[:, [1]] - values[:, [0]])
        np.testing.assert_allclose(difference(0), values[:, [1]] - values[:, [0]])
        np.testing.assert_allclose(difference(1), values[:, [0]] - values[:, [1]])
    for reference, label in ((0, "stimulus"), (1, "constant")):
        fig, ax = plt.subplots()
        summary.boxPlot(summary.getDiffAIC(reference), reference, h=ax)
        assert [text.get_text() for text in ax.get_xticklabels()] == [label]
        plt.close(fig)


def test_defaults_mean_the_first_neuron(two_neurons: Trial) -> None:
    edges = np.linspace(0.0, 8.0, 9)
    first = two_neurons.nspikeColl.getNST(0)
    np.testing.assert_array_equal(two_neurons.getSpikeVector(edges.tolist()), first.to_binned_counts(edges))
    ensemble = two_neurons.nspikeColl.getEnsembleNeuronCovariates()
    assert ensemble.getCovLabelsFromMask() == ["2:[0,0.001]"]


def test_ensemble_history_of_a_single_neuron_is_empty() -> None:
    spikes = nstColl([nspikeTrain([0.1, 0.2, 0.4], "1", 100.0, 0.0, 0.5, makePlots=-1)])
    trial = Trial(spikes, CovColl([Covariate(TIME, WAVE, "Stimulus", "time", "s", "", ["stim"])]))
    trial.setEnsCovHist([0.0, 0.01])
    trial.setEnsCovMask()
    assert trial.getEnsCovMatrix(0).shape[1] == 0


def _network_spikes() -> tuple[np.ndarray, np.ndarray]:
    """Neuron 0 excites neuron 1, neuron 1 inhibits neuron 2, each for 5 ms after a spike."""
    dt = 0.001
    draws = np.random.default_rng(3).random((20_000, 3))
    log_p = np.log(dt * np.array([30.0, 20.0, 50.0]))
    weights = np.zeros((3, 3))
    weights[0, 1], weights[1, 2] = 1.2, -2.0
    spikes = np.zeros(draws.shape)
    for k in range(draws.shape[0]):
        spikes[k] = draws[k] < np.exp(log_p + spikes[max(k - 5, 0):k].sum(axis=0) @ weights)
    return np.arange(draws.shape[0]) * dt, spikes


@pytest.mark.parametrize("names", [("1", "2", "3"), ("", "", ""), ("M1", "S1", "VPM")])
def test_granger_matrix_finds_a_simulated_network(names: tuple[str, str, str]) -> None:
    time, spikes = _network_spikes()
    trains = [nspikeTrain(time[spikes[:, k] > 0], names[k], 1000.0, 0.0, time[-1], makePlots=-1) for k in range(3)]
    trial = Trial(nstColl(trains), CovColl([Covariate(time, np.ones(time.size), "Baseline", "time", "s", "", ["mu"])]))
    trial.setEnsCovHist([0.0, 0.005])
    _, gamma, phi, _, significant = Analysis.computeGrangerCausalityMatrix(trial)
    np.testing.assert_array_equal(significant, [[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    assert phi[0, 1] > 10.0
    assert phi[1, 2] < -10.0
    np.testing.assert_allclose(np.abs(phi), np.abs(gamma))
