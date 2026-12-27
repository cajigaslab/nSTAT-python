"""Goal-directed (reach-target) branches of the point-process decoders.

``REFERENCE_*`` are the outputs of the MATLAB source on the same inputs
(``PPAF.m`` and ``PPHF.m`` of ``cajigaslab/nSTAT@25c99e7``, run unmodified in
GNU Octave 8.4).  From v0.5.0 to v0.6.1 the port was one step off here.
"""
from __future__ import annotations

import numpy as np
import pytest

from nstat import CIF
from nstat.decoding_algorithms import DecodingAlgorithms

DT = 0.01
N_CELLS, N_STEPS = 6, 40
A1 = np.array([[1.0, DT], [0.0, 0.95]])
A2 = np.array([[1.0, DT], [0.0, 0.9]])
Q1 = np.diag([1e-4, 0.05])
P_IJ = np.array([[0.98, 0.02], [0.02, 0.98]])
MU = np.full(N_CELLS, -2.0)
BETA = np.array([[1.0, -1.0, 0.5, -0.5, 0.8, -0.3], [0.2, 0.4, -0.6, 0.1, -0.2, 0.5]])
TARGET = np.array([1.0, 0.0])
TARGET_COV = np.eye(2) * 1e-4
PRIOR = {"x0": [np.zeros(2)] * 2, "Pi0": [np.eye(2) * 0.1] * 2}

STEPS = [1, 20, 39]
REFERENCE_HYBRID = [
    [0.723991780759454, 0.6123648627024654, 0.9624413798195126],
    [-0.18202625244357645, 0.43040387076460607, -0.2847994421875815],
]
REFERENCE_SINGLE = [
    [0.7408268123574683, 0.6259462225939028, 0.9579548913114753],
    [-0.1572404665279793, 0.3903395338878571, -0.27714149093411844],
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


def test_target_decoders_match_the_matlab_source():
    for hybrid_filter in (_hybrid_linear, _hybrid_cif):
        hybrid = hybrid_filter(yT=TARGET, PiT=TARGET_COV)[1]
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
