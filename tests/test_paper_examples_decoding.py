"""Decoding in the paper examples (Examples 5, 5b and 6 of ``nSTATPaperExamples``).

Examples 5 and 5b used to fit a linear regression to the true signal and test it
on the same samples.  MATLAB decodes with the point-process adaptive filter.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import nstat.paper_examples
import nstat.paper_examples_full
from nstat.paper_examples_full import run_experiment5, run_experiment5b, run_experiment6
from nstat.paper_figures import (
    build_example05_goal_vs_free,
    build_example05_reach_setup,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reach() -> tuple[dict, dict]:
    return run_experiment5b(n_sims=4, return_payload=True)


@pytest.mark.parametrize("seed", [11, 0, 1, 2, 3])
def test_example5_decode_follows_the_stimulus(seed: int) -> None:
    summary, data = run_experiment5(seed=seed, return_payload=True)
    stimulus = data["stimulus"]
    assert summary["decode_rmse"] < 0.5  # 0.55 to 0.69 with the regression
    assert summary["decode_rmse"] == pytest.approx(np.sqrt(np.mean((data["decoded"] - stimulus) ** 2)))
    covered = (stimulus >= data["ci_low"]) & (stimulus <= data["ci_high"])
    assert covered.mean() > 0.9


def test_example5_starts_from_matlabs_prior() -> None:
    """x0 and Pi0 are zero, so the filter starts at 0 and gets less certain with time."""
    _, data = run_experiment5(return_payload=True)
    width = data["ci_high"] - data["ci_low"]
    assert abs(data["decoded"][0]) < 0.1
    assert width[0] < 0.5 * np.median(width)


def test_example5_is_the_same_in_both_modules() -> None:
    assert nstat.paper_examples.run_experiment5 is nstat.paper_examples_full.run_experiment5


def test_example5b_simulates_matlabs_reach(reach: tuple[dict, dict]) -> None:
    _, data = reach
    assert data["time_s"][[0, -1]] == pytest.approx([0.0, 2.0])
    assert [data["x_true"][0], data["y_true"][0]] == [0.0, 0.0]
    assert [data["x_true"][-1], data["y_true"][-1]] == pytest.approx([-0.35, 0.20], abs=1e-3)
    assert np.hypot(data["vx_true"][-1], data["vy_true"][-1]) < 1e-3  # at rest again, in m/s


def test_example5b_only_the_goal_decode_ends_at_the_target(reach: tuple[dict, dict]) -> None:
    summary, data = reach
    target = np.array([data["x_true"][-1], data["y_true"][-1]])
    miss_goal = np.linalg.norm(data["decoded_goal"][:, :2, -1] - target, axis=1)
    miss_free = np.linalg.norm(data["decoded_free"][:, :2, -1] - target, axis=1)
    assert miss_goal.max() < 0.003  # metres
    assert miss_free.min() > 0.01
    for axis in ("x", "y"):
        spread = data[f"{axis}_true"].std()
        assert summary[f"decode_rmse_{axis}_goal"] < summary[f"decode_rmse_{axis}"] < 0.5 * spread


def test_example5b_bands_come_from_the_filters(reach: tuple[dict, dict]) -> None:
    """Without the target the position gets less certain until the end of the reach."""
    _, data = reach
    for axis in (0, 1):
        free, goal = data["decoded_free_sd"][0, axis], data["decoded_goal_sd"][0, axis]
        assert np.all(np.diff(free) > 0.0)
        assert max(goal[0], goal[-1]) < 0.1 * goal.max()


def test_example5b_figures_are_in_centimetres(reach: tuple[dict, dict]) -> None:
    summary, data = reach
    results = {"experiment5b": summary}, {"experiment5b": data}
    for build in (build_example05_reach_setup, build_example05_goal_vs_free):
        fig = build(*results)
        x, y = fig.axes[0].get_lines()[0].get_data()
        assert [x[-1], y[-1]] == pytest.approx([-35.0, 20.0], abs=0.1)
        plt.close(fig)


def test_example6_band_is_the_uncertainty_of_the_filter() -> None:
    """Narrow at the start and at the target, which the filter knows, wide in between."""
    _, data = run_experiment6(REPO_ROOT, return_payload=True)
    decoded = np.isfinite(data["decoded_x"])
    for axis in ("x", "y"):
        sd = data[f"decoded_{axis}_sd"]
        np.testing.assert_array_equal(np.isfinite(sd), decoded)
        sd = sd[decoded]
        assert max(sd[0], sd[-1]) < 0.05 * sd.max()
        error = np.abs(data[f"decoded_{axis}"] - data[f"{axis}_pos"])[decoded]
        assert np.mean(error <= 1.96 * sd) > 0.9
