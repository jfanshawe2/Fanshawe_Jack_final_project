"""Minimum-jerk segments and missions: oracle O11, plus the section 3 course definition."""

import numpy as np
import pytest

P0 = np.array([0.1, -0.2, 0.3])
P1 = np.array([1.5, 0.7, 1.2])
DUR = 2.5


@pytest.fixture
def mj():
    from drone.trajectory import MinJerk

    return MinJerk(P0, P1, DUR)


def test_O11_minjerk_endpoints(mj):
    """O11: p, v, a at t = 0 and t = duration equal (p0, 0, 0) and (p1, 0, 0). Tolerance 1e-12:
    exact polynomial."""
    p, v, a = (np.asarray(x) for x in mj.sample(0.0))
    np.testing.assert_allclose(p, P0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(v, 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a, 0.0, atol=1e-12, rtol=0)
    p, v, a = (np.asarray(x) for x in mj.sample(DUR))
    np.testing.assert_allclose(p, P1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(v, 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a, 0.0, atol=1e-12, rtol=0)


def test_O11_minjerk_holds_after_duration(mj):
    """O11 / SPEC section 2: holds p1 (v = a = 0) after duration. Exact, 1e-12."""
    for t in (DUR + 1e-3, DUR + 3.0):
        p, v, a = (np.asarray(x) for x in mj.sample(t))
        np.testing.assert_allclose(p, P1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(v, 0.0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a, 0.0, atol=1e-12, rtol=0)


def test_O11_minjerk_is_the_quintic(mj):
    """O11 (consequence): the quintic with zero v, a at both ends is unique,
    p = p0 + (p1 - p0)(10 s^3 - 15 s^4 + 6 s^5), s = t / T. Checked at interior times against that
    closed form, including the midpoint (p0 + p1)/2 with peak speed 1.875 |dp| / T. Tolerance
    1e-12 (1e-11 on a, which carries 1/T^2 scaling): exact polynomial."""
    dp = P1 - P0
    for t in (0.3, DUR / 2, 1.9):
        s = t / DUR
        pe = P0 + dp * (10 * s**3 - 15 * s**4 + 6 * s**5)
        ve = dp * (30 * s**2 - 60 * s**3 + 30 * s**4) / DUR
        ae = dp * (60 * s - 180 * s**2 + 120 * s**3) / DUR**2
        p, v, a = (np.asarray(x) for x in mj.sample(t))
        np.testing.assert_allclose(p, pe, atol=1e-12, rtol=0)
        np.testing.assert_allclose(v, ve, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a, ae, atol=1e-11, rtol=0)
    p, v, _ = (np.asarray(x) for x in mj.sample(DUR / 2))
    np.testing.assert_allclose(p, (P0 + P1) / 2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(v, 1.875 * dp / DUR, atol=1e-12, rtol=0)


# The course of SPEC section 3: hold 1 s at (0,0,0.3); up to (0,0,1.5) in 3 s; hold 1 s; down to
# (0,0,1.2) in 2 s; hold 1 s; through to (5,0,1.2) in 6 s; hold 3 s. Total 17 s.
COURSE_TOTAL = 1 + 3 + 1 + 2 + 1 + 6 + 3


def test_course_mission_definition():
    """SPEC section 3: total time, the hold positions, yaw 0 throughout, and the phase name in the
    middle of each motion/hold (the holds between motions are not tested for a phase name because
    the SPEC does not say which phase they belong to). Positions exact to 1e-12."""
    from drone.trajectory import course_mission

    m = course_mission()
    assert m.total_time == pytest.approx(COURSE_TOTAL, abs=1e-12)
    holds = {0.0: (0, 0, 0.3), 0.5: (0, 0, 0.3), 4.5: (0, 0, 1.5), 7.5: (0, 0, 1.2),
             15.0: (5.0, 0, 1.2), 17.0: (5.0, 0, 1.2)}
    for t, pe in holds.items():
        ref = m.sample(t)
        np.testing.assert_allclose(np.asarray(ref.p), pe, atol=1e-12, err_msg=f"t={t}")
        np.testing.assert_allclose(np.asarray(ref.v), 0.0, atol=1e-12, err_msg=f"t={t}")
        np.testing.assert_allclose(np.asarray(ref.a), 0.0, atol=1e-12, err_msg=f"t={t}")
    for t in np.linspace(0.0, COURSE_TOTAL, 69):
        assert float(m.sample(t).yaw) == 0.0
    phases = {0.5: "start", 2.5: "up", 6.0: "down", 11.0: "through", 16.0: "hold"}
    for t, name in phases.items():
        assert m.phase(t) == name, f"t={t}: phase {m.phase(t)!r}, expected {name!r}"


def test_course_mission_reference_is_smooth():
    """SPEC sections 2-3: missions are built from MinJerk segments, so the reference is continuous
    in p and v. Checked on a 1 ms grid: no jump larger than v_max dt (+ round-off)."""
    from drone.trajectory import course_mission

    m = course_mission()
    ts = np.arange(0.0, COURSE_TOTAL, 1e-3)
    P = np.array([np.asarray(m.sample(t).p) for t in ts])
    V = np.array([np.asarray(m.sample(t).v) for t in ts])
    # Fastest segment: through, 5 m in 6 s, peak speed 1.875 * 5 / 6 = 1.5625 m/s; peak accel
    # 5.7735 * 5 / 36 = 0.80 m/s^2.
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) <= 1.5625 * 1e-3 + 1e-9
    assert np.max(np.linalg.norm(np.diff(V, axis=0), axis=1)) <= 0.81 * 1e-3 + 1e-9
