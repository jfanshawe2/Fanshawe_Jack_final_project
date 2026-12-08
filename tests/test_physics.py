"""Plant checks on the MuJoCo model: oracles O3 (free fall) and O4 (left-right mirror)."""

import mujoco
import numpy as np
import pytest

from conftest import DT, G, set_thrusts


def test_model_timestep_and_scenes():
    """SPEC sections 1-2: timestep 0.002 s; both scenes build."""
    from drone.model import build_model

    for scene in ("empty", "course"):
        m = build_model(scene=scene)
        assert m.opt.timestep == pytest.approx(DT, abs=1e-15)
        assert m.nu >= 4


def test_set_get_state_round_trip(empty_model):
    """SPEC section 2: set_state places the drone; get_state reads it back (exact, 1e-12)."""
    from drone.state import get_state, set_state

    d = mujoco.MjData(empty_model)
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p, v, w = np.array([0.1, -0.2, 1.3]), np.array([0.5, 0.0, -0.1]), np.array([0.01, 0.02, -0.03])
    set_state(empty_model, d, p, v=v, R=R, w=w)
    st = get_state(empty_model, d)
    np.testing.assert_allclose(st.p, p, atol=1e-12)
    np.testing.assert_allclose(st.v, v, atol=1e-12)
    np.testing.assert_allclose(st.R, R, atol=1e-12)
    np.testing.assert_allclose(st.w, w, atol=1e-12)


def _free_fall_final_z(m, z0=2.0, duration=0.5):
    """Height after a motors-off fall from rest of `duration` seconds, stepping MuJoCo directly (fresh read)."""
    from drone.state import get_state, set_state

    d = mujoco.MjData(m)
    set_state(m, d, np.array([0.0, 0.0, z0]))
    set_thrusts(m, d, np.zeros(4))
    for _ in range(int(round(duration / m.opt.timestep))):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    return get_state(m, d).p[2]


def _free_fall_worst_error(m, z0=2.0, duration=0.5):
    """Largest |z - (z0 - g t^2 / 2)| over a motors-off fall from rest, stepping MuJoCo directly."""
    from drone.state import get_state, set_state

    d = mujoco.MjData(m)
    set_state(m, d, np.array([0.0, 0.0, z0]))
    set_thrusts(m, d, np.zeros(4))
    t0 = d.time
    worst = 0.0
    for _ in range(int(round(duration / m.opt.timestep))):
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)  # fresh kinematics: after mj_step they are one step old (review finding B1)
        t = d.time - t0
        worst = max(worst, abs(get_state(m, d).p[2] - (z0 - 0.5 * G * t * t)))
    return worst


def test_O3_air_slows_the_fall(empty_model):
    """O3 (revised): with the model's air on, the fall must lag the vacuum result by more than the vacuum
    run's integration error, so the drag that made the original O3 fail is real and in the right direction.
    Signed comparison (review finding R4): the drone with air must end HIGHER than in vacuum by more than 1 cm."""
    from drone.model import build_model

    vac = build_model(scene="empty")
    vac.opt.density, vac.opt.viscosity = 0.0, 0.0
    assert _free_fall_final_z(empty_model) - _free_fall_final_z(vac) > 0.01


def test_O3_free_fall():
    """O3 (revised 2026-12-07, student-approved): motors off from rest at z0 = 2 m, air turned off
    (density = viscosity = 0), z(t) = z0 - g t^2 / 2 for t <= 0.5 s.
    Tolerance 1 cm: semi-implicit Euler error g dt t / 2 ~ 5 mm. The 1/2 g t^2 oracle is a vacuum result;
    with the model's air on, drag adds ~6 cm in 0.5 s (DEV_LOG F1), so air is off for this check only.

    MuJoCo is stepped directly with zero ctrl so the check depends only on the model and on
    set_state / get_state. The comparison uses the change in z, so it holds whether ``p`` is the
    body origin or the COM (R stays I in a torque-free fall)."""
    from drone.model import build_model
    from drone.state import get_state, set_state

    m = build_model(scene="empty")
    m.opt.density, m.opt.viscosity = 0.0, 0.0
    d = mujoco.MjData(m)
    z0 = 2.0
    set_state(m, d, np.array([0.0, 0.0, z0]))
    set_thrusts(m, d, np.zeros(4))
    t0 = d.time
    zs0 = get_state(m, d).p[2]
    assert zs0 == pytest.approx(z0, abs=1e-12)
    worst = 0.0
    n = int(round(0.5 / m.opt.timestep))
    for _ in range(n):
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)  # fresh kinematics (review finding B1)
        t = d.time - t0
        z = get_state(m, d).p[2]
        worst = max(worst, abs(z - (z0 - 0.5 * G * t * t)))
    assert d.time - t0 == pytest.approx(0.5, abs=1e-9)
    assert worst < 0.01, f"max |z - analytic| = {worst:.4g} m"


def _run_thrust_sequence(model, seq_fn, duration=1.0, z0=1.5):
    from drone.state import get_state, set_state

    d = mujoco.MjData(model)
    set_state(model, d, np.array([0.0, 0.0, z0]))
    t0 = d.time
    P = []
    n = int(round(duration / model.opt.timestep))
    for _ in range(n):
        set_thrusts(model, d, seq_fn(d.time - t0))
        mujoco.mj_step(model, d)
        P.append(np.array(get_state(model, d).p, dtype=float))
    return np.array(P)


def test_O4_left_right_mirror(empty_model):
    """O4: a thrust sequence and its left-right mirror (swap rotors 1<->2 and 3<->4) give
    y(t) -> -y(t) and the same x(t), z(t) over 1 s. Tolerance 1e-6 m: the model is left-right
    symmetric (rotors 1/2 and 3/4 are y-mirror pairs with opposite yaw gear).

    The sequence is asymmetric in all three moment axes and varies sinusoidally, starting at
    z = 1.5 m on the empty scene; the test also checks the motion is not trivially symmetric
    (|y| grows beyond 1 mm) and that the drone stays clear of the floor."""
    base = np.array([3.4, 3.2, 3.1, 3.3])
    amp = np.array([0.15, 0.10, 0.12, 0.08])
    freq = np.array([1.3, 2.1, 0.7, 1.7])
    phase = np.array([0.0, 0.9, 2.0, 0.4])

    def seq(t):
        return base + amp * np.sin(2 * np.pi * freq * t + phase)

    def mirrored(t):
        return seq(t)[[1, 0, 3, 2]]

    P = _run_thrust_sequence(empty_model, seq)
    Pm = _run_thrust_sequence(empty_model, mirrored)

    assert np.max(np.abs(P[:, 1])) > 1e-3, "sequence too weak to test the mirror"
    assert np.min(P[:, 2]) > 0.3 and np.min(Pm[:, 2]) > 0.3, "drone came near the floor"
    np.testing.assert_allclose(Pm[:, 0], P[:, 0], atol=1e-6, rtol=0)
    np.testing.assert_allclose(Pm[:, 1], -P[:, 1], atol=1e-6, rtol=0)
    np.testing.assert_allclose(Pm[:, 2], P[:, 2], atol=1e-6, rtol=0)
