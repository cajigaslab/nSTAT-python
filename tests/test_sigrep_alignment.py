"""Spike bins must stay on the time grid of the covariates.

``getSigRep`` used to round the bin width (30 Hz: 0.0333 s) and to widen the
bins where there are more than a million of them.  Bin ``k`` of the spikes and
sample ``k`` of the covariates were then at different times, and the GLM paired
the spikes with covariates from another moment.
"""

from __future__ import annotations

import numpy as np
import pytest

from nstat import (
    Analysis,
    ConfigColl,
    Covariate,
    CovColl,
    Trial,
    TrialConfig,
    nspikeTrain,
    nstColl,
)


@pytest.mark.parametrize(
    "rate, n_samples",
    [(30.0, 43_799), (60.0, 84_001), (300.0, 300_001), (512.0, 512_001), (1000.0, 1_200_001)],
)
def test_every_spike_is_in_the_bin_of_its_sample(rate: float, n_samples: int) -> None:
    time = np.arange(n_samples) / rate
    expected = np.sort(np.random.default_rng(3).choice(n_samples, 400, replace=False))
    train = nspikeTrain(time[expected], minTime=0.0, maxTime=float(time[-1]), makePlots=-1)
    signal = train.getSigRep(1.0 / rate)
    assert signal.time.size == n_samples
    np.testing.assert_array_equal(np.flatnonzero(signal.data[:, 0]), expected)


def test_time_stamps_with_six_decimals_keep_the_last_bin() -> None:
    """Video frames at 30 Hz, as in the place cell data of the paper."""
    time = np.round(np.arange(41_348) / 30.0, 6)
    train = nspikeTrain([time[7], time[-1]], minTime=0.0, maxTime=float(time[-1]), makePlots=-1)
    assert np.flatnonzero(train.getSigRep(1.0 / 30.0).data[:, 0]).tolist() == [7, 41_347]


@pytest.mark.parametrize("rate, seconds", [(30.0, 1400.0), (1000.0, 1100.0)])
def test_glm_finds_the_effect_of_a_covariate_in_a_long_recording(rate: float, seconds: float) -> None:
    """Published: 0.06 at 30 Hz and 0.01 at 1 kHz, where the true effect is 1."""
    time = np.arange(int(rate * seconds) + 1) / rate
    stimulus = np.sin(2.0 * np.pi * time / 3.0)
    spikes = time[np.random.default_rng(1).random(time.size) < 5.0 * np.exp(stimulus) / rate]
    train = nspikeTrain(spikes, minTime=0.0, maxTime=float(time[-1]), makePlots=-1)
    covariate = Covariate(time, np.column_stack([np.ones_like(time), stimulus]), "Stimulus", "time", "s", "", ["mu", "x"])
    trial = Trial(nstColl([train]), CovColl([covariate]))
    fit = Analysis.RunAnalysisForNeuron(trial, 0, ConfigColl([TrialConfig([["Stimulus", "mu", "x"]], rate, [])]))
    baseline, effect = np.asarray(fit.b[0], dtype=float)
    assert rate * np.exp(baseline) == pytest.approx(5.0, rel=0.05)
    assert effect == pytest.approx(1.0, abs=0.06)


def test_l_statistic_of_two_close_spikes_does_not_ask_for_endless_bins(monkeypatch: pytest.MonkeyPatch) -> None:
    train = nspikeTrain([10.0, 10.0 + 1e-6], minTime=0.0, maxTime=2000.0, makePlots=-1)
    widths: list[float] = []
    original = nspikeTrain.getSigRep

    def record(self, binwidth=None, *args):
        widths.append(float(binwidth))
        return original(self, binwidth, *args)

    monkeypatch.setattr(nspikeTrain, "getSigRep", record)
    assert train.getLStatistic() == 2.0
    assert 2000.0 / widths[0] < 1e6
