"""Goal-directed (reach-target) branches of the point-process decoders.

``REFERENCE_*`` are the outputs of nstat v0.4.4 on the same inputs.  v0.4.4 is
older than the 0-based index migration in v0.5.0, which
shifted these branches by one step.
"""
from __future__ import annotations

import numpy as np
import pytest

from nstat import CIF
from nstat.decoding_algorithms import DecodingAlgorithms

DT = 0.01
N_CELLS, N_STEPS = 6, 40
A1 = np.array([[1.0, DT], [0.0, 0.95]])
A2 = np.array([[1.0, DT], [0.0, 0.7]])
Q1 = np.diag([1e-4, 0.05])
P_IJ = np.array([[0.98, 0.02], [0.02, 0.98]])
MU = np.full(N_CELLS, -2.0)
BETA = np.array([[1.0, -1.0, 0.5, -0.5, 0.8, -0.3], [0.2, 0.4, -0.6, 0.1, -0.2, 0.5]])
TARGET = np.array([1.0, 0.0])
TARGET_COV = np.eye(2) * 1e-4
PRIOR = {"x0": [np.zeros(2)] * 2, "Pi0": [np.eye(2) * 0.1] * 2}

STEPS = [1, 20, 39]
REFERENCE_HYBRID = [
    [0.7862282116486371, 0.6321776997438115, 0.9507978785420079],
    [-0.24039957052300126, 0.19130933659957328, -0.2618945024528735],
]
REFERENCE_SINGLE = [
    [0.390851553987593, 0.5471284523865628, 0.9591381202632874],
    [0.1289240720088769, 1.042227332037529, -0.28295955999398004],
]


def _spikes() -> np.ndarray:
    dN = np.zeros((N_CELLS, N_STEPS))
    steps = np.arange(N_STEPS)
    dN[steps % N_CELLS, steps] = 1.0
    dN[:, ::3] = 0.0
    return dN


def _hybrid_linear(beta=BETA, **target):
    return DecodingAlgorithms.PPHybridFilterLinear(
        [A1, A2], [Q1, 2 * Q1], P_IJ, [0.5, 0.5], _spikes(), MU, beta, "poisson", DT,
        **PRIOR, **target,
    )


def _hybrid_cif(**target):
    cifs = [
        CIF([MU[c], *BETA[:, c]], ["1", "x", "v"], ["x", "v"], "poisson")
        for c in range(N_CELLS)
    ]
    return DecodingAlgorithms.PPHybridFilter(
        [A1, A2], [Q1, 2 * Q1], P_IJ, [0.5, 0.5], _spikes(), cifs, DT, **PRIOR, **target
    )


def _single(beta=BETA):
    return DecodingAlgorithms.PPDecodeFilterLinear(
        A1, Q1, _spikes(), MU, beta, "poisson", DT, None, None,
        np.zeros(2), np.eye(2) * 0.1, TARGET, TARGET_COV,
    )


def test_target_decoders_match_the_release_before_the_index_migration():
    hybrid = _hybrid_linear(yT=TARGET, PiT=TARGET_COV)[1]
    np.testing.assert_allclose(hybrid[:, STEPS], REFERENCE_HYBRID, rtol=1e-10)
    np.testing.assert_allclose(_single()[2][:, STEPS], REFERENCE_SINGLE, rtol=1e-10)


def test_target_decoders_reach_the_target_without_informative_spikes():
    flat = np.zeros_like(BETA)
    hybrid = _hybrid_linear(beta=flat, yT=TARGET, PiT=TARGET_COV)[1]
    single = _single(beta=flat)[2]
    assert hybrid[0, -1] == pytest.approx(TARGET[0], abs=0.05)
    assert single[0, -1] == pytest.approx(TARGET[0], abs=0.05)


@pytest.mark.parametrize(
    "target",
    [
        {"yT": TARGET, "PiT": TARGET_COV},
        {"yT": TARGET},
        {"yT": [TARGET, None], "PiT": [TARGET_COV, None]},
    ],
    ids=["shared", "no-covariance", "one-model"],
)
def test_cif_hybrid_filter_uses_the_target(target):
    """With log-linear CIFs both hybrid filters are the same model."""
    with_target = _hybrid_cif(**target)
    for got, expected in zip(with_target[:4], _hybrid_linear(**target)[:4]):
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)
    assert np.abs(with_target[1] - _hybrid_cif()[1]).max() > 0.05


def test_cif_hybrid_filter_rejects_target_options_it_cannot_honour():
    with pytest.raises(NotImplementedError, match="PPHybridFilter"):
        _hybrid_cif(yT=TARGET, estimateTarget=1)
    with pytest.raises(ValueError, match="yT"):
        _hybrid_cif(PiT=TARGET_COV)
    with pytest.raises(ValueError, match="yT"):
        _hybrid_cif(estimateTarget=1)
