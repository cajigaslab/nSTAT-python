"""Paper Example 2 (whisker stimulus) on made-up data with a known lag and a known history effect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from nstat import paper_examples, paper_examples_full

LAG_S = 0.06
STIMULUS_EFFECT = 0.25  # per volt
BASELINE_HZ = 12.0
REFRACTORY_S = 0.004


def _stimulus_v(time: np.ndarray) -> np.ndarray:
    return 5.0 + 1.6 * sum(np.sin(2.0 * np.pi * f * time + phase) for f, phase in ((1.3, 0.4), (2.9, 2.0), (4.7, 5.1)))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A recording of 20 s at 1 kHz, in the file of the example."""
    rng = np.random.default_rng(5)
    time = np.arange(20_000) * 0.001
    probability = 0.001 * BASELINE_HZ * np.exp(STIMULUS_EFFECT * _stimulus_v(time - LAG_S))
    spikes = np.zeros(time.size)
    last = -1.0
    for k in np.flatnonzero(rng.random(time.size) < probability):
        if time[k] - last > REFRACTORY_S:
            spikes[k], last = 1.0, time[k]
    folder = tmp_path_factory.mktemp("data") / "Explicit Stimulus" / "Dir3" / "Neuron1" / "Stim2"
    folder.mkdir(parents=True)
    savemat(folder / "trngdataBis.mat", {"t": _stimulus_v(time), "y": spikes})
    return folder.parents[3]


@pytest.fixture(scope="module")
def example2(data_dir: Path) -> tuple[dict[str, float], dict[str, object]]:
    return paper_examples_full.run_experiment2(data_dir, return_payload=True)


def test_example2_finds_the_lag_the_stimulus_and_the_history(example2) -> None:
    summary, payload = example2
    assert summary["peak_lag_seconds"] == pytest.approx(LAG_S, abs=0.005)
    # Every term of the model is in the data, so each step improves the fit.
    for score in ("aic", "bic"):
        assert summary[f"model1_{score}"] > summary[f"model2_{score}"] + 50.0
        assert summary[f"model2_{score}"] > summary[f"model3_{score}"] + 20.0

    stimulus = payload["glm_m2"]["names"].index("stim")
    assert payload["glm_m2"]["lower"][stimulus] < STIMULUS_EFFECT < payload["glm_m2"]["upper"][stimulus]
    # A constant is in every model, so the fitted and the observed mean rate agree.
    np.testing.assert_allclose(payload["rate_hz"].mean(axis=0), 1000.0 * payload["spike_indicator_full"].mean(), rtol=0.01)

    # The chosen windows end with the refractory period, and only the model
    # with history passes the KS test.
    chosen = int(summary["num_history_windows"])
    assert payload["history_times_s"][chosen] == pytest.approx(REFRACTORY_S, abs=0.0015)
    assert np.all(payload["coef_values"][:chosen] < 0.0)
    limit = float(payload["ks_ci"][0])
    distance = [np.max(np.abs(payload[f"ks_{name}_empirical"] - payload["ks_ideal"])) for name in ("const", "stim", "hist")]
    assert distance[0] > limit > distance[2]


def test_short_version_of_example2_agrees_with_the_full_one(data_dir: Path, example2) -> None:
    summary, payload = paper_examples.run_experiment2(data_dir, return_payload=True)
    assert summary == example2[0]
    for model in (1, 2, 3):
        assert payload[f"rate{model}_binned_hz"].mean() == pytest.approx(payload["obs_rate_hz"].mean(), rel=0.01)
