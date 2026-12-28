"""Goal-directed (reach-target) branches of the point-process decoders.

When the spikes carry no information, a decoder with a target must return the
distribution of the path given the target.  ``_path_given_target`` computes it
directly from the joint Gaussian distribution of the states and the target.

``REFERENCE_*`` are the outputs of the MATLAB source on the same inputs
(``PPAF.m`` and ``PPHF.m`` of ``cajigaslab/nSTAT@01b1650``, run unmodified in
GNU Octave 8.4).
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
X0, PI0 = np.zeros(2), np.eye(2) * 0.1
PRIOR = {"x0": [X0] * 2, "Pi0": [PI0] * 2}

STEPS = [1, 20, 39]
REFERENCE_HYBRID = [
    [0.7373236690312766, 0.8290261232258641, 0.9973786204023845],
    [0.3259648480467302, 0.8034600088082176, 0.0001917473559051362],
]
REFERENCE_SINGLE = [
    [0.7518871098078019, 0.8468002762137512, 0.9974492483244781],
    [0.3287778854546273, 0.8296606130712962, 0.00022911371441825117],
]


def _spikes() -> np.ndarray:
    dN = np.zeros((N_CELLS, N_STEPS))
    steps = np.arange(N_STEPS)
    dN[steps % N_CELLS, steps] = 1.0
    dN[:, ::3] = 0.0
    return dN


def _cifs(beta=BETA) -> list[CIF]:
    return [CIF([MU[c], *beta[:, c]], ["1", "x", "v"], ["x", "v"], "poisson") for c in range(N_CELLS)]


def _hybrid_linear(**target):
    return DecodingAlgorithms.PPHybridFilterLinear(
        [A1, A2], [Q1, 2 * Q1], P_IJ, [0.5, 0.5], _spikes(), MU, BETA, "poisson", DT,
        **PRIOR, **target,
    )


def _hybrid_cif(**target):
    return DecodingAlgorithms.PPHybridFilter(
        [A1, A2], [Q1, 2 * Q1], P_IJ, [0.5, 0.5], _spikes(), _cifs(), DT, **PRIOR, **target
    )


def _one_model(A, Q, dN, beta, Pi0, PiT):
    """States and covariances of the four decoders for a single model."""
    cifs, args = _cifs(beta), (X0, Pi0, TARGET, PiT)
    hybrid_args = ([X0], [Pi0], [TARGET], [PiT])
    D = DecodingAlgorithms
    return {
        "PPDecodeFilterLinear": D.PPDecodeFilterLinear(A, Q, dN, MU, beta, "poisson", DT, None, None, *args)[2:4],
        "PPDecodeFilter": D.PPDecodeFilter(A, Q, None, dN, cifs, DT, *args)[2:4],
        "PPHybridFilterLinear": D.PPHybridFilterLinear(
            [A], [Q], [[1.0]], [1.0], dN, MU, beta, "poisson", DT, None, None, *hybrid_args
        )[1:3],
        "PPHybridFilter": D.PPHybridFilter([A], [Q], [[1.0]], [1.0], dN, cifs, DT, *hybrid_args)[1:3],
    }


def _path_given_target(A, Q, num_steps, x0, Pi0, yT, PiT):
    """Mean and covariance of every state given the target."""
    A, Q = (np.broadcast_to(np.atleast_3d(M), (2, 2, num_steps)) for M in (A, Q))
    means, covs = [x0], [Pi0]
    for n in range(num_steps):
        means.append(A[..., n] @ means[-1])
        covs.append(A[..., n] @ covs[-1] @ A[..., n].T + Q[..., n])
    error, precision = yT - means[-1], np.linalg.inv(covs[-1] + PiT)
    to_end = np.eye(2)
    for n in range(num_steps, 0, -1):
        gain = covs[n] @ to_end.T @ precision
        means[n] = means[n] + gain @ error
        covs[n] = covs[n] - gain @ to_end @ covs[n]
        to_end = to_end @ A[..., n - 1]
    return np.array(means[1:]).T, np.moveaxis(np.array(covs[1:]), 0, -1)


_rng = np.random.default_rng(3)
A_VARYING = A1[..., None] + 0.03 * _rng.standard_normal((2, 2, N_STEPS))
Q_VARYING = Q1[..., None] * np.exp(_rng.standard_normal(N_STEPS))


@pytest.mark.parametrize(
    ("A", "Q", "Pi0", "PiT", "num_steps"),
    [
        pytest.param(A1, Q1, PI0, TARGET_COV, N_STEPS, id="constant-model"),
        pytest.param(A_VARYING, Q_VARYING, PI0, TARGET_COV, N_STEPS, id="time-varying-model"),
        pytest.param(A1, Q1, PI0, None, N_STEPS, id="exact-target"),
        pytest.param(A1, Q1, np.zeros((2, 2)), TARGET_COV, N_STEPS, id="known-start"),
        pytest.param(A2, Q1, PI0, TARGET_COV, 400, id="state-that-decays"),
    ],
)
def test_path_without_informative_spikes_is_exact(A, Q, Pi0, PiT, num_steps):
    mean, cov = _path_given_target(A, Q, num_steps, X0, Pi0, TARGET, 0.0 if PiT is None else PiT)
    # The last covariances are zero for an exact target; PPDecode_predict then
    # keeps the one before (MATLAB's ``rcond`` test).
    steps = slice(None, -2) if PiT is None else slice(None)
    decoded = _one_model(A, Q, np.zeros((N_CELLS, num_steps)), np.zeros_like(BETA), Pi0, PiT)
    for name, (x, W) in decoded.items():
        np.testing.assert_allclose(x, mean, rtol=0, atol=1e-10, err_msg=name)
        np.testing.assert_allclose(W[..., steps], cov[..., steps], rtol=0, atol=1e-10, err_msg=name)


def test_decoders_agree_for_one_log_linear_model():
    decoded = _one_model(A1, Q1, _spikes(), BETA, PI0, TARGET_COV)
    x, W = decoded.pop("PPDecodeFilterLinear")
    np.testing.assert_allclose(x[:, STEPS], REFERENCE_SINGLE, rtol=1e-10)
    for name, (x_other, W_other) in decoded.items():
        np.testing.assert_allclose(x_other, x, rtol=0, atol=1e-10, err_msg=name)
        np.testing.assert_allclose(W_other, W, rtol=0, atol=1e-10, err_msg=name)


def test_hybrid_filters_match_the_matlab_source():
    for hybrid_filter in (_hybrid_linear, _hybrid_cif):
        hybrid = hybrid_filter(yT=TARGET, PiT=TARGET_COV)[1]
        np.testing.assert_allclose(hybrid[:, STEPS], REFERENCE_HYBRID, rtol=1e-10)


def test_adaptive_filter_uses_place_fields_with_a_target():
    """The log-intensity of a place field is not linear in the position."""
    centres = np.array([[-0.5, 0.5, -0.5, 0.5, 0.0, 0.0], [-0.5, -0.5, 0.5, 0.5, -0.2, 0.3]])
    cifs = [
        CIF([-1.0 - 2.0 * c @ c, *(4.0 * c), -2.0, -2.0], ["1", "x", "y", "x^2", "y^2"], ["x", "y"], "poisson")
        for c in centres.T
    ]
    A, Q, target, dN = np.eye(2), np.eye(2) * 1e-3, np.array([0.5, 0.5]), _spikes()

    x, W = DecodingAlgorithms.PPDecodeFilter(A, Q, None, dN, cifs, DT, X0, PI0, target, TARGET_COV)[2:4]
    x_hybrid, W_hybrid = DecodingAlgorithms.PPHybridFilter(
        [A], [Q], [[1.0]], [1.0], dN, cifs, DT, [X0], [PI0], [target], [TARGET_COV]
    )[1:3]

    np.testing.assert_allclose(x, x_hybrid, rtol=0, atol=1e-10)
    np.testing.assert_allclose(W, W_hybrid, rtol=0, atol=1e-10)
    np.testing.assert_allclose(x[:, -1], target, atol=0.02)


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
