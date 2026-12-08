"""Mixer and model parameters: oracles O1, O2 (SPEC section 4), plus the section 1-2 model facts."""

import mujoco
import numpy as np
import pytest

from conftest import G, HOVER_KEYFRAME_THRUST, MASS, actuator_ids, drone_body_id


def test_params_mass_g_limits(params):
    """SPEC section 1: mass 1.325 kg, g = 9.81, thrust limits [0, 13] N (exact model data)."""
    assert params.mass == pytest.approx(MASS, abs=1e-12)
    assert params.g == pytest.approx(G, abs=1e-12)
    assert params.t_min == pytest.approx(0.0, abs=1e-12)
    assert params.t_max == pytest.approx(13.0, abs=1e-12)


def test_params_geometry_matches_model(empty_model, params):
    """SPEC section 2: r = rotor (x, y) relative to the centre of mass, k from the actuator gear,
    J = body-frame inertia about the COM. Compared to values read independently from MuJoCo;
    tolerance 1e-9 because both are exact model data."""
    m = empty_model
    b = drone_body_id(m)
    com = m.body_ipos[b]
    ids = actuator_ids(m)
    r_expected = np.array([m.site_pos[m.actuator_trnid[a, 0]][:2] - com[:2] for a in ids])
    k_expected = np.array([m.actuator_gear[a, 5] for a in ids])
    np.testing.assert_allclose(np.asarray(params.r), r_expected, atol=1e-9)
    np.testing.assert_allclose(np.asarray(params.k), k_expected, atol=1e-9)
    np.testing.assert_allclose(np.asarray(params.k), [-0.0201, 0.0201, -0.0201, 0.0201], atol=1e-12)

    Rq = np.zeros(9)
    mujoco.mju_quat2Mat(Rq, m.body_iquat[b])
    Rq = Rq.reshape(3, 3)
    J_expected = Rq @ np.diag(m.body_inertia[b]) @ Rq.T
    np.testing.assert_allclose(np.asarray(params.J), J_expected, atol=1e-9)


def test_mixer_matrix_structure(params):
    """SPEC section 1-2: thrust along body +z at rotor (x, y) gives f = sum T, Mx = sum y T,
    My = -sum x T, Mz = sum k T. Exact algebra, 1e-12."""
    from drone.mixer import mixer_matrix

    A = np.asarray(mixer_matrix(params))
    r = np.asarray(params.r)
    assert A.shape == (4, 4)
    np.testing.assert_allclose(A[0], np.ones(4), atol=1e-12)
    np.testing.assert_allclose(A[1], r[:, 1], atol=1e-12)
    np.testing.assert_allclose(A[2], -r[:, 0], atol=1e-12)
    np.testing.assert_allclose(A[3], np.asarray(params.k), atol=1e-12)


def test_O1_hover_thrusts(params):
    """O1: thrusts_from_wrench(mg, 0) gives mg/4 per rotor, equal to the hover keyframe
    (3.2495625 N). Tolerance 1e-6 N: exact algebra."""
    from drone.mixer import thrusts_from_wrench

    T = np.asarray(thrusts_from_wrench(params, params.mass * params.g, np.zeros(3)))
    assert T.shape == (4,)
    np.testing.assert_allclose(T, params.mass * params.g / 4.0, atol=1e-6)
    np.testing.assert_allclose(T, HOVER_KEYFRAME_THRUST, atol=1e-6)


@pytest.mark.parametrize(
    "f, M",
    [
        (13.0, (0.0, 0.0, 0.0)),
        (12.0, (0.05, -0.03, 0.02)),
        (15.0, (-0.2, 0.1, -0.05)),
        (8.0, (0.1, 0.1, 0.03)),
    ],
)
def test_O2_mixer_round_trip(params, f, M):
    """O2: wrench_from_thrusts(thrusts_from_wrench(f, M)) returns (f, M) when unclipped.
    Tolerance 1e-9: exact algebra. The cases are chosen to be well inside [0, 13] N per rotor,
    which the test asserts first."""
    from drone.mixer import thrusts_from_wrench, wrench_from_thrusts

    M = np.asarray(M, dtype=float)
    T = np.asarray(thrusts_from_wrench(params, f, M))
    assert np.all(T > params.t_min) and np.all(T < params.t_max), f"case is clipped: T = {T}"
    f2, M2 = wrench_from_thrusts(params, T)
    assert float(f2) == pytest.approx(f, abs=1e-9)
    np.testing.assert_allclose(np.asarray(M2), M, atol=1e-9)


def test_thrusts_from_wrench_clips(params):
    """SPEC section 2: thrusts_from_wrench clips to [t_min, t_max]."""
    from drone.mixer import thrusts_from_wrench

    T_hi = np.asarray(thrusts_from_wrench(params, 100.0, np.zeros(3)))
    T_lo = np.asarray(thrusts_from_wrench(params, -10.0, np.zeros(3)))
    np.testing.assert_allclose(T_hi, params.t_max, atol=1e-12)
    np.testing.assert_allclose(T_lo, params.t_min, atol=1e-12)
