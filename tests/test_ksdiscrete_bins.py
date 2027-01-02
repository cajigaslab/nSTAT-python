"""Discrete-time KS test: which time bins belong to an inter-spike interval.

Haslinger, Pipa & Brown (2010) rescale the interval between two spikes with
the bins *after* the first spike's bin, and a random part of the second
spike's own bin.  ``nstat.fit._ksdiscrete`` used 0-based spike bins in
MATLAB's 1-based formula (versions 0.5.0 to 0.8.0), so that every interval
was one bin too early: it held the first spike's bin and not the second's.
The gold case ``ksdiscrete_exactness.mat`` cannot show that (its probabilities
are 1, its rescaled times infinite), and the tests against the clean-room
oracle switch the discrete-time correction off.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from nstat import Analysis, Covariate, nspikeTrain

_THIRD_PARTY = Path(__file__).resolve().parent / "parity" / "_third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from time_rescale_oracle import time_rescaling_ks_test

PK = np.array([0.02, 0.30, 0.05, 0.01, 0.10, 0.40, 0.20, 0.03, 0.15, 0.50, 0.25, 0.02])
SPIKES = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=float)
DRAWS = np.array([0.25, 0.75, 0.50])

# Output of ``ksdiscrete`` in MATLAB nSTAT 1.8.0 (``Analysis.m``, run in Octave
# 8.4 with ``rand`` replaced by DRAWS) for PK and SPIKES.
MATLAB_RST = np.array([0.012578782206860073, 0.78875540477509321, 1.0196567101669514])
MATLAB_RSTOLDSORT = np.array([0.051293294387550578, 0.84938002659152811, 1.1738073899942099])


def test_rescaled_times_are_those_of_matlab() -> None:
    rst, rstsort, _, _, rstoldsort = Analysis.ksdiscrete(PK, SPIKES, "spiketrain", random_values=DRAWS)
    np.testing.assert_allclose(rst, MATLAB_RST, rtol=1e-12)
    np.testing.assert_allclose(rstsort, np.sort(MATLAB_RST), rtol=1e-12)
    np.testing.assert_allclose(rstoldsort, MATLAB_RSTOLDSORT, rtol=1e-12)


def test_spike_indices_give_the_same_as_the_spike_train() -> None:
    from_indices = Analysis.ksdiscrete(PK, np.flatnonzero(SPIKES), "spikeind", random_values=DRAWS)
    np.testing.assert_allclose(from_indices[0], MATLAB_RST, rtol=1e-12)


def test_compute_ks_stats_uses_the_same_bins() -> None:
    dt = 0.001
    time = np.arange(PK.size) * dt
    spikes = nspikeTrain(time[SPIKES > 0], "1", dt, 0.0, float(time[-1]), "time", "s", "", "", -1)
    rate = Covariate(time, PK / dt, "lambda", "time", "s", "Hz", ["lambda"])
    Z, *_ = Analysis.computeKSStats(spikes, rate, 1, random_values=DRAWS)
    np.testing.assert_allclose(np.asarray(Z).reshape(-1), MATLAB_RST, rtol=1e-9)


def test_intervals_without_the_correction_are_those_of_the_oracle() -> None:
    hazard = -np.log1p(-PK)
    oracle = time_rescaling_ks_test(hazard, SPIKES, dt=1.0)
    rstoldsort = Analysis.ksdiscrete(PK, SPIKES, "spiketrain", random_values=DRAWS)[4]
    np.testing.assert_allclose(rstoldsort, np.sort(oracle.rescaled_isis), rtol=1e-12)


def _bursting_neuron(rng: np.random.Generator, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Spikes whose probability jumps within a few bins after each spike."""
    gain = np.array([0.0, 6.0, 12.0, 12.0, 8.0, 4.0, 2.0])
    draws = rng.random(n_bins)
    p = np.full(n_bins, 0.01)
    spikes = np.zeros(n_bins)
    since_last = n_bins
    for k in range(n_bins):
        if since_last < gain.size:
            p[k] *= gain[since_last]
        since_last += 1
        if draws[k] < p[k]:
            spikes[k] = 1.0
            since_last = 0
    return np.maximum(p, 1e-10), spikes


def test_true_model_of_a_bursting_neuron_is_accepted() -> None:
    """The model that made the spikes is rejected in about 5% of recordings.

    With the bins one too early it was rejected in two of three.
    """
    rejected = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        p, spikes = _bursting_neuron(rng, 30_000)
        n = int(spikes.sum()) - 1
        rstsort, xks, band = Analysis.ksdiscrete(p, spikes, "spiketrain", random_values=rng.random(n))[1:4]
        rejected += bool(np.max(np.abs(1.0 - np.exp(-rstsort) - xks)) > band)
    assert rejected <= 4
