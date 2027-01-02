"""Fit results with several models: validation data, selection, merging, new data."""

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
    FitResSummary,
    Trial,
    TrialConfig,
    nspikeTrain,
    nstColl,
)
from nstat.fit import FitResult

DT = 0.001
TIME = np.arange(10_001) * DT
STIMULUS = np.sin(2 * np.pi * 0.7 * TIME)
SPIKES = np.random.default_rng(0).random(TIME.size) < np.exp(-3.0 + STIMULUS)
TERMS = [["Baseline", "mu"], ["Stimulus", "x"]]
CONFIGS = [
    TrialConfig(TERMS[:1], 1 / DT, [], name="constant"),
    TrialConfig(TERMS, 1 / DT, [], name="stimulus"),
    TrialConfig(TERMS, 1 / DT, [0.0, 0.002], name="history"),
]


def _fit(configs=CONFIGS, partition=(), spikes=SPIKES, **options) -> FitResult:
    train = nspikeTrain(TIME[spikes], "1", 1 / DT, 0.0, TIME[-1], makePlots=-1)
    covariates = [
        Covariate(TIME, np.ones(TIME.size), "Baseline", "time", "s", "", ["mu"]),
        Covariate(TIME, STIMULUS, "Stimulus", "time", "s", "mm", ["x"]),
    ]
    trial = Trial(nstColl([train]), CovColl(covariates))
    if partition:
        trial.setTrialPartition(list(partition))
    return Analysis.RunAnalysisForNeuron(trial, 0, ConfigColl(configs), 0, **options)


def _probability(fit: FitResult, model: int, stimulus: np.ndarray) -> np.ndarray:
    """Spike probability per bin, with no history."""
    coefficients = fit.b[model]
    mass = np.exp(coefficients[0] + (coefficients[1] * stimulus if model else np.zeros(stimulus.size)))
    return mass / (1 + mass) if fit.fitType[model] == "binomial" else mass


@pytest.mark.parametrize("algorithm", ["GLM", "BNLRCG"])
def test_validation_is_scored_on_the_spikes_of_its_own_window(algorithm) -> None:
    fit = _fit(CONFIGS[:2], partition=(0.0, 5.0, 8.0), Algorithm=algorithm)
    window = slice(5000, 8001)
    expected = []
    for model in range(2):
        p = _probability(fit, model, STIMULUS[window])
        expected.append(np.sum(np.where(SPIKES[window], np.log(p), np.log1p(-p))))

    np.testing.assert_allclose(fit.computeValLambda()[1], expected, rtol=1e-10)
    np.testing.assert_allclose(fit.validation.logLL, expected, rtol=1e-10)
    assert expected[1] > expected[0] + 40
    ks_constant, ks_stimulus = fit.validation.KSStats[:, 0]
    assert ks_constant > 2 * ks_stimulus
    fit.plotValidation()
    plt.close("all")


@pytest.mark.parametrize("algorithm", ["GLM", "BNLRCG"])
def test_history_that_is_left_out_of_new_data_counts_as_zero(algorithm) -> None:
    fit = _fit(Algorithm=algorithm)
    stimulus = np.array([-1.0, 0.2, 0.9])
    ones = np.ones(stimulus.size)
    for model in (1, 2):
        expected = _probability(fit, model, stimulus) / DT
        np.testing.assert_allclose(fit.evalLambda(model, [ones, stimulus]), expected, rtol=1e-12)
        np.testing.assert_allclose(fit.evalLambda(model, [stimulus]), expected, rtol=1e-12)


@pytest.mark.parametrize("models", [[1], [2, 0], [1, 2]])
def test_selected_models_keep_their_own_rate_and_ks_values(models) -> None:
    fit = _fit(partition=(0.0, 5.0, 8.0))
    subset = fit.getSubsetFitResult(models)
    for part, whole in ((subset, fit), (subset.validation, fit.validation)):
        np.testing.assert_array_equal(part.lambda_signal.data, whole.lambda_signal.data[:, models])
        np.testing.assert_array_equal(FitResSummary(part).KSStats[0], whole.KSStats[models, 0])
        for k, model in enumerate(models):
            assert part.computeKSStats(k) == whole.computeKSStats(model)


def test_merged_results_keep_their_ks_values() -> None:
    first, second = _fit(CONFIGS[:1]), _fit(CONFIGS[1:])
    summary = FitResSummary(first.mergeResults(second))
    np.testing.assert_array_equal(summary.KSStats[0], np.concatenate([first.KSStats, second.KSStats])[:, 0])
    np.testing.assert_array_equal(summary.withinConfInt[0], [0.0, 1.0, 1.0])


def test_time_correction_of_the_ks_test_can_be_switched_off() -> None:
    fit = _fit()
    corrected = fit.KSStats.copy()
    plain = _fit(DTCorrection=0).KSStats  # Without the correction nothing is drawn at random.
    assert np.all(np.abs(plain - corrected) > 1e-6)
    Analysis.KSPlot(fit, DTCorrection=0, makePlot=0)
    np.testing.assert_array_equal(fit.KSStats, plain)


@pytest.mark.parametrize("options, window_s", [({}, 0.01), ({"windowSize": 0.5}, 0.5), ({"windowSize": 1e-5}, DT)])
def test_residual_is_drawn_over_windows_of_10_ms(options, window_s) -> None:
    fit = _fit(CONFIGS[:2])
    expected = [fit.computeFitResidual(model, windowSize=window_s) for model in range(2)]
    limit = 1.1 * max(np.abs(residual.data).max() for residual in expected)
    for ax in (fit.plotResidual(**options), Analysis.plotFitResidual(fit, **options)):
        for line, residual in zip(ax.get_lines(), expected):
            np.testing.assert_allclose(np.diff(line.get_xdata()), window_s)
            np.testing.assert_array_equal(line.get_ydata(), residual.data[:, 0])
        np.testing.assert_allclose(ax.get_ylim(), [-limit, limit])
    plt.close("all")


def test_a_coefficient_without_data_does_not_hide_the_others() -> None:
    never_in_a_row = SPIKES & ~np.concatenate([[False], SPIKES[:-1]])
    history = TrialConfig(TERMS, 1 / DT, [0.0, 0.001, 0.003], name="history")
    fit = _fit([CONFIGS[1], history], spikes=never_in_a_row)
    values, labels, errors = fit.getCoeffsWithLabels(1)
    first_window = labels.index("[0,0.001]")
    assert errors[first_window] > 100

    params = fit.computePlotParams()
    rows = [params["xLabels"].index(label) for label in labels]
    expected = np.where(np.arange(len(labels)) == first_window, np.nan, values)
    np.testing.assert_array_equal(params["bAct"][rows, 1], expected)

    ax = fit.plotCoeffs()
    assert len(ax.get_xticks()) == len(labels)
    assert np.ptp(ax.get_ylim()) < 10
    plt.close("all")


def test_goodness_of_fit_covers_all_trials_of_a_fit() -> None:
    trials, bins = 4, 1001
    spikes = SPIKES[: trials * bins].reshape(trials, bins)
    trains = [nspikeTrain(TIME[:bins][row], "1", 1 / DT, 0.0, 1.0, makePlots=-1) for row in spikes]
    joined = nspikeTrain(TIME[: trials * bins][spikes.reshape(-1)], "1", 1 / DT, 0.0, trials * bins * DT, makePlots=-1)
    rate = Covariate(TIME[: trials * bins], np.full(trials * bins, spikes.mean() / DT), "rate", "time", "s", "Hz", ["1"])

    def results(train):
        fit = FitResult(train, [["mu"]], [0], [], [], rate, [np.zeros(1)], [0.0], [None], [0.0], [0.0], [0.0], ConfigColl(CONFIGS[:1]), [], [], "poisson")
        np.random.seed(0)
        return fit.computeKSStats(0)["ks_stat"], fit.U.size, np.asarray(fit.computeFitResidual(0, windowSize=0.01).data)

    (ks, intervals, residual), (ks_joined, intervals_joined, residual_joined) = results(trains), results(joined)
    assert intervals == intervals_joined == spikes.sum() - 1
    assert ks == pytest.approx(ks_joined, rel=1e-12)
    np.testing.assert_allclose(residual, residual_joined, atol=1e-9)
