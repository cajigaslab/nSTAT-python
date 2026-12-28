"""``PPDecode_predict`` keeps MATLAB's ``rcond`` test on the predicted covariance.

The step returns ``A W_u A' + Q`` unless that matrix is singular to working
precision; then it returns ``W_u``.  v0.5.6 to v0.6.1 tested the determinant
instead of the condition number.  A determinant is also tiny when the states
only differ in scale, so the filters skipped the covariance prediction for a
position / velocity / acceleration state, and the hybrid filter of paper
Example 5 stayed at its starting point when it had no reach target.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from nstat.DecodingAlgorithms import DecodingAlgorithms

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def example05():
    path = REPO_ROOT / "examples" / "paper" / "example05_decoding_ppaf_pphf.py"
    spec = importlib.util.spec_from_file_location("example05_decoding_ppaf_pphf", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_covariance_of_states_with_different_scales_is_propagated() -> None:
    """Position, velocity and acceleration variances of 1e-8, 1e-4 and 1."""
    dt = 0.001
    A = np.eye(6)
    A[[0, 1, 2, 3], [2, 3, 4, 5]] = dt
    A[[0, 1], [4, 5]] = dt**2 / 2
    Q = np.diag([0.0, 0.0, 0.0, 0.0, 1e-2, 1e-2])
    W_u = np.diag([1e-8, 1e-8, 1e-4, 1e-4, 1.0, 1.0])
    expected = A @ W_u @ A.T + Q
    assert 1.0 / np.linalg.cond(expected, 1) > 1e6 * np.finfo(float).eps

    _, W_p = DecodingAlgorithms.PPDecode_predict(np.zeros(6), W_u, A, Q)

    np.testing.assert_allclose(W_p, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("diag_p", "keeps_prediction"),
    [
        pytest.param([1.0, 1e-15], True, id="rcond-above-eps"),
        pytest.param([1.0, 1e-17], False, id="rcond-below-eps"),
        pytest.param([1.0, 0.0], False, id="singular"),
        pytest.param([0.0, 0.0], False, id="zero"),
        pytest.param([1.0, np.nan], False, id="nan"),
        pytest.param([1.0, np.inf], False, id="inf"),
    ],
)
def test_posterior_covariance_is_kept_only_below_the_rcond_limit(diag_p, keeps_prediction) -> None:
    """MATLAB: ``if rcond(W_p) < eps || isnan(rcond(W_p)), W_p = W_u``."""
    W_u = np.array([[2.0, 0.5], [0.5, 3.0]])

    _, W_p = DecodingAlgorithms.PPDecode_predict(np.zeros(2), W_u, np.zeros((2, 2)), np.diag(diag_p))

    np.testing.assert_array_equal(W_p, np.diag(diag_p) if keeps_prediction else W_u)


def test_hybrid_filter_with_one_model_is_the_adaptive_filter(example05) -> None:
    """With a single model there is nothing to mix, so both filters agree.

    ``PPDecodeFilterLinear`` predicts its covariance inline and never had the
    determinant test, so it is an independent check on the reach model.
    """
    fix = example05._load_hybrid_fixture()
    rng = np.random.default_rng(0)
    num_cells = 40
    moving = np.flatnonzero(np.any(fix["X"][4:] != 0.0, axis=0))
    A = fix["A"][1]
    Q = np.diag(np.var(np.diff(fix["X"][:, moving], axis=1), axis=1))
    Q[:4, :4] = 0.0
    mu = np.log(10.0 * fix["delta"]) + rng.standard_normal(num_cells)
    beta = np.zeros((6, num_cells))
    beta[2:4] = 10.0 * (rng.random((2, num_cells)) - 0.5)
    dN = example05._simulate_binomial_spikes(fix["X"], mu, beta, rng)
    x0, Pi0 = fix["X"][:, 0], fix["Px0"][1]

    _, _, x_u, W_u, *_ = DecodingAlgorithms.PPDecodeFilterLinear(
        A, Q, dN, mu, beta, "binomial", fix["delta"], None, None, x0, Pi0
    )
    _, X, W, *_ = DecodingAlgorithms.PPHybridFilterLinear(
        [A], [Q], np.ones((1, 1)), np.ones(1), dN, [mu], [beta], "binomial", fix["delta"], None, None, [x0], [Pi0]
    )

    np.testing.assert_allclose(X, x_u, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(W, W_u, rtol=1e-9, atol=1e-18)


def test_hybrid_filter_follows_the_paper_reach_without_a_target(example05) -> None:
    """One simulation of paper Example 5, part C.  The reach is 20 cm long."""
    result = example05._run_part_c(seed=0, n_sims=1)
    X, X_est = result["X"], result["X_estNTAll"][:, :, 0]
    after_reach = slice(np.flatnonzero(result["mstate"] == 2)[-1] + 1, None)

    position_rmse = np.sqrt(np.mean((X_est[:2] - X[:2]) ** 2))
    hold_detected = np.mean(result["S_estNTAll"][0, after_reach] == 1)

    assert position_rmse < 0.03  # metres; 0.09 when the estimate does not move
    assert hold_detected > 0.5  # 0 when the filter reports "moving" throughout
