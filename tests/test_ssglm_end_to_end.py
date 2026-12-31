"""End-to-end numerical tests for the state-space GLM (``ssglmFB``).

The rest of the suite only signature-checks the SSGLM (see
``test_audit_bug_fixes.py``). These tests actually *fit* an SSGLM from spike
data, so the EM initialization + forward-backward path is exercised in CI.

They are regression tests for the three MATLAB->Python port bugs fixed in
``nstat/trial.py`` (cajigaslab/nSTAT-python#248):
  1. ``_psth_glm_coeffs`` read fit index 1 instead of 0;
  2. ``estimateVarianceAcrossTrials`` indexed columns by realization number in
     the backward loop;
  3. ``estimateVarianceAcrossTrials`` propagated -120 empty-bin sentinels into Q,
     exploding the state-noise variance;
for the start values of EM, which came from the first trial alone through v0.7.0;
and for the ``PPSS_EStep`` covariance-update regularization that keeps the EM
from aborting on an ``eigh`` non-convergence for high-rate / sparse units.
"""

from __future__ import annotations

import numpy as np
import pytest

from nstat import nspikeTrain, nstColl
from nstat.trial import SpikeTrainCollection


def _poisson_trials(rate_hz, n_trials, dur=1.5, sample_rate=1000.0, seed=0):
    """A collection of homogeneous-Poisson trials (movements), one nspikeTrain each."""
    rng = np.random.default_rng(seed)
    trains = [
        nspikeTrain(
            np.sort(rng.uniform(0.0, dur, rng.poisson(rate_hz * dur))),
            sampleRate=sample_rate,
            minTime=0.0,
            maxTime=dur,
        )
        for _ in range(n_trials)
    ]
    return nstColl(trains)


def test_estimate_variance_across_trials_is_physical():
    """Q must be finite and O(1) on clean data (bug 3: it was ~1e3-1e4)."""
    coll = _poisson_trials(rate_hz=12.0, n_trials=40, seed=1)
    Q = np.asarray(coll.estimateVarianceAcrossTrials(8, None, 4, "poisson"))
    assert Q.shape == (8, 8)
    assert np.all(np.isfinite(Q))
    # State-noise variance for a stationary unit should be small, not exploding.
    assert np.median(np.diag(Q)) < 10.0, np.diag(Q)


def _rising_trials(n_trials=16, low=10.0, high=40.0, bins=600, seed=1):
    """The rate rises from trial to trial; the first trials hold only a few spikes."""
    rng = np.random.default_rng(seed)
    trains = []
    for rate in np.linspace(low, high, n_trials):
        train = nspikeTrain(np.flatnonzero(rng.random(bins) < rate / 1000.0) / 1000.0, name="1", makePlots=-1)
        train.setMinTime(0.0)
        train.setMaxTime((bins - 1) / 1000.0)
        trains.append(train)
    return nstColl(trains)


@pytest.mark.parametrize(
    "width, duration, pulses, moved",
    [
        (0.2, 1.0, 5, {}),
        (0.05, 1.0, 20, {2: 51, 3: 49, 5: 51, 6: 49}),
        (0.1, 1.0, 10, {2: 101, 3: 99}),
        (0.05, 2.0, 40, {2: 51, 3: 49, 5: 51, 6: 49, 11: 51, 12: 49, 16: 51, 17: 49}),
        (0.026, 0.052, 2, {}),
    ],
)
def test_pulses_hold_the_samples_of_matlab(width, duration, pulses, moved):
    """Samples per pulse, printed by ``nstColl.generateUnitImpulseBasis`` in MATLAB R2026a.

    A sample on the edge between two pulses can go to either one, because of rounding.
    """
    basis = SpikeTrainCollection.generateUnitImpulseBasis(width, 0.0, duration, 1000.0).data
    expected = np.full(pulses, round(width * 1000))
    expected[-1] += 1
    for pulse, samples in moved.items():
        expected[pulse] = samples
    assert np.array_equal(basis.sum(axis=0), expected)
    assert basis.shape[0] == round(duration * 1000) + 1


def test_start_values_come_from_all_trials():
    coll, nb = _rising_trials(), 6
    dN, _, x0, gamma0, _ = coll._ssglm_start(nb, None, 2, "poisson", np.random.default_rng(0))
    perPulse = dN.sum(axis=0).reshape(nb, -1)
    assert dN[0].sum() < 10 < perPulse.sum(axis=1).min()
    assert np.allclose(np.exp(x0), perPulse.sum(axis=1) / (len(dN) * perPulse.shape[1]), rtol=0.03)
    assert gamma0.size == 0

    windows = np.array([0.0, 0.001, 0.002, 0.003])
    _, _, x0, gamma0, _ = coll._ssglm_start(nb, windows, 2, "poisson", np.random.default_rng(0))
    pooled = np.asarray(coll.psthGLM(0.599 / nb, windows, "poisson")[2].b[0], dtype=float).reshape(-1)
    assert np.allclose(np.concatenate([x0, gamma0]), pooled)


def test_estimate_variance_skips_empty_bins_of_each_basis_function(monkeypatch):
    """A row with fewer valid fits was filled up with zeros, as if the rate had jumped."""
    fits = np.array([[-3.0, -3.2, -3.1, -3.4, -3.3, -3.5], [-3.0, -120.0, -3.2, -3.1, -120.0, -3.3]])
    columns = iter(fits.T)
    monkeypatch.setattr(SpikeTrainCollection, "_psth_glm_coeffs", lambda self, *a: (next(columns), np.zeros(0)))
    Q = _poisson_trials(rate_hz=12.0, n_trials=8, seed=1).estimateVarianceAcrossTrials(2, None, 6, "poisson")
    expected = [np.var(np.diff(row[row > -30.0]), ddof=1) for row in fits]
    assert np.allclose(np.diag(Q), expected)


def test_ssglm_follows_a_rising_rate_with_few_spikes_per_pulse():
    """Through v0.7.0 the rates of this neuron came out above 1e6 spikes/s."""
    coll = _rising_trials()
    windows = np.array([0.0, 0.001, 0.002, 0.003])
    forward = coll.ssglm(windows, 10, 6, "poisson", np.random.default_rng(0))
    both = coll.ssglmFB(windows, 10, 6, "poisson", np.random.default_rng(0))
    for xK in (forward[0], both[0]):
        rate = 1000.0 * np.exp(xK).mean(axis=0)
        assert rate.max() < 80.0
        assert rate[:3].mean() < 0.7 * rate[-3:].mean()
        # The start state was held at the mean of all trials, which looked like a fall.
        assert rate[0] < 1.1 * rate[:6].min()
    # Both estimate the same parameters from the same likelihood.
    assert abs(forward[4] - both[8]) < 1.0


@pytest.mark.slow
def test_ssglmFB_runs_and_recovers_rate():
    """Full ssglmFB fit: documented return shape + a sane recovered state.

    Exercises all three fixed bugs (init crashes) plus a stable EM.
    """
    rate_hz, n_trials, dur, sr, nb = 14.0, 40, 1.5, 1000.0, 6
    coll = _poisson_trials(rate_hz, n_trials, dur=dur, sample_rate=sr, seed=2)

    out = coll.ssglmFB(windowTimes=None, numBasis=nb, numVarEstIter=4)
    assert len(out) == 12, "ssglmFB should return the documented 12-tuple"

    xK = np.asarray(out[0], dtype=float)      # across-trial log-rate state
    Qhat = np.asarray(out[3], dtype=float)
    assert xK.shape == (nb, n_trials)
    assert np.all(np.isfinite(xK))
    assert np.all(np.isfinite(Qhat))

    # Median recovered rate (exp(state) / delta) should land near the truth.
    recovered_hz = float(np.exp(np.median(xK)) * sr)
    assert 0.4 * rate_hz < recovered_hz < 2.5 * rate_hz, recovered_hz


@pytest.mark.slow
def test_ssglmFB_does_not_abort_on_high_rate_bursty_unit():
    """Regularized E-step must not raise eigh non-convergence on a hard unit.

    High rate + a sparse silent bin is the configuration that previously made
    ``np.linalg.eigh`` throw "Eigenvalues did not converge" mid-EM.
    """
    rng = np.random.default_rng(3)
    dur, sr = 1.5, 1000.0
    trains = []
    for _ in range(30):
        # Bursty high-rate spikes in the first half, silent second half (sparse bins).
        burst = np.sort(rng.uniform(0.0, 0.6, rng.poisson(120 * 0.6)))
        trains.append(nspikeTrain(burst, sampleRate=sr, minTime=0.0, maxTime=dur))
    coll = nstColl(trains)

    out = coll.ssglmFB(windowTimes=None, numBasis=6, numVarEstIter=4)
    xK = np.asarray(out[0], dtype=float)
    assert np.all(np.isfinite(xK))
    # State stays within the physical bound enforced by the regularization.
    assert np.max(np.abs(xK)) <= 50.0 + 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
