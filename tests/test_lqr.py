"""Hover linearization and LQR: oracles O5 and O6."""

import mujoco
import numpy as np

from conftest import HOVER_KEYFRAME_THRUST, drone_body_id, free_dofadr, set_thrusts


def _fd_input_matrix(model, h=1e-3):
    """Finite-difference B (12x4) of the hover dynamics, measured with MuJoCo.

    Inputs [df, Mx, My, Mz] are applied as an extra force/torque through ``data.xfrc_applied`` on
    top of the hover-keyframe thrusts (3.2495625 N each). That is independent of the
    implementation's mixer: MuJoCo documents ``xfrc_applied`` as a Cartesian force and torque in
    the world frame applied at the body's centre of mass. At hover R = I, so world = body and the
    world-z force is a change of the body-z thrust.

    Reading the accelerations (MuJoCo free-joint convention): ``qacc[0:3]`` is the linear
    acceleration of the body-frame origin in world coordinates and ``qacc[3:6]`` is the angular
    acceleration in the body (local) frame. The SPEC's ``w`` is in the body frame, so ``qacc[3:6]``
    is used as is. The linearization is a rigid-body model about the centre of mass, so the COM
    acceleration is formed as a_com = a_origin + alpha_world x (x_com - x_origin) (the
    w x (w x r) term vanishes at w = 0). Without this, a pure torque would appear to accelerate
    p, because the X2's body origin sits 5.4 cm below its COM.

    Rows of p and roll-pitch-yaw are zero: the input enters only through v' and w' (p' = v and
    rpy' = w at hover do not depend on the input). Central differences; the map is linear in
    xfrc_applied, so the only error is round-off.
    """
    from drone.state import set_state

    b = drone_body_id(model)
    dof = free_dofadr(model)
    d = mujoco.MjData(model)

    def accel(wrench):
        set_state(model, d, np.array([0.0, 0.0, 1.0]))
        set_thrusts(model, d, np.full(4, HOVER_KEYFRAME_THRUST))
        d.xfrc_applied[:] = 0.0
        d.xfrc_applied[b, 2] = wrench[0]
        d.xfrc_applied[b, 3:6] = wrench[1:4]
        mujoco.mj_forward(model, d)
        a_origin = d.qacc[dof : dof + 3].copy()
        alpha_body = d.qacc[dof + 3 : dof + 6].copy()
        Rb = d.xmat[b].reshape(3, 3)
        a_com = a_origin + np.cross(Rb @ alpha_body, d.xipos[b] - d.xpos[b])
        return a_com, alpha_body

    B = np.zeros((12, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        ap, wp = accel(e)
        am, wm = accel(-e)
        B[3:6, j] = (ap - am) / (2 * h)
        B[9:12, j] = (wp - wm) / (2 * h)
    return B


def test_O5_hover_linearization_B_matches_mujoco(empty_model, params):
    """O5: analytic B of hover_linearization matches MuJoCo finite differences at hover,
    within 2% per non-zero entry (finite-difference error).

    "Non-zero" is taken as |entry| > 1e-6 in either matrix, so an analytic B that misses an
    entry MuJoCo shows (or invents one MuJoCo does not) also fails."""
    from drone.controllers.lqr import hover_linearization

    A, B = hover_linearization(params)
    A, B = np.asarray(A), np.asarray(B)
    assert A.shape == (12, 12) and B.shape == (12, 4)
    B_fd = _fd_input_matrix(empty_model)
    bad = []
    for i in range(12):
        for j in range(4):
            a, f = B[i, j], B_fd[i, j]
            if max(abs(a), abs(f)) > 1e-6 and abs(a - f) > 0.02 * max(abs(a), abs(f)):
                bad.append((i, j, a, f))
    assert not bad, "B mismatches (row, col, analytic, finite-difference): " + repr(bad)
    # Sanity: the measured entries are the expected physics (1/m on z, J^-1 on w).
    assert abs(B_fd[5, 0] - 1.0 / params.mass) < 0.02 / params.mass
    np.testing.assert_allclose(B_fd[9:12, 1:4], np.linalg.inv(np.asarray(params.J)), rtol=0.02, atol=1e-6)


def test_O5_A_kinematic_structure(params):
    """Supporting check for O5 (SPEC section 2 state order [p, v, rpy, w]): at hover p' = v,
    rpy' = w and v' = g * (pitch, -roll) on x, y. Exact algebra, 1e-12."""
    from drone.controllers.lqr import hover_linearization

    A, _ = hover_linearization(params)
    A = np.asarray(A)
    np.testing.assert_allclose(A[0:3, 3:6], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(A[6:9, 9:12], np.eye(3), atol=1e-12)
    g = params.g
    # x forward, y left, z up; small roll phi about x and pitch theta about y, body thrust f = mg:
    # world thrust direction R e3 ~ (theta, -phi, 1), so x'' = g theta and y'' = -g phi.
    np.testing.assert_allclose(A[3, 7], g, atol=1e-12)
    np.testing.assert_allclose(A[4, 6], -g, atol=1e-12)


def test_O6_lqr_closed_loop_stable(params):
    """O6: the LQR closed loop A - B K is stable: every eigenvalue real part < 0 (definition)."""
    from drone.controllers.lqr import LQRController, hover_linearization

    A, B = (np.asarray(x) for x in hover_linearization(params))
    ctrl = LQRController(params, Q=None, R=None)
    K = np.asarray(ctrl.K)
    assert K.shape == (4, 12)
    eig = np.linalg.eigvals(A - B @ K)
    assert np.all(eig.real < 0), f"max real part {eig.real.max():.3g}"
