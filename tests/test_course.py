"""The standard course with both controllers: oracle O10 (plus the section 2 course geometry)."""

import mujoco
import numpy as np
import pytest


@pytest.fixture(scope="module")
def course_results():
    """One full course run (about 17 s simulated) per controller on scene="course"."""
    from drone.controllers.geometric import GeometricController
    from drone.controllers.lqr import LQRController
    from drone.model import build_model, params_from_model
    from drone.sim import metrics, run
    from drone.trajectory import course_mission

    from conftest import GEOMETRIC_GAINS

    out = {}
    for name in ("geometric", "lqr"):
        model = build_model(scene="course")
        params = params_from_model(model)
        if name == "geometric":
            ctrl = GeometricController(params, **GEOMETRIC_GAINS)
        else:
            ctrl = LQRController(params, Q=None, R=None)
        mission = course_mission()
        log = run(ctrl, mission, model=model)
        out[name] = (log, metrics(log), mission)
    return out


def test_course_wall_geometry():
    """SPEC section 2: the course wall is at x = 3.6 m with an opening centred at (3.6, 0, 1.2).
    Probed with ray casts from the drone's side (x = 3.0) along +x: rays through the opening pass
    the wall plane, rays through the wall stop at its near face x = 3.6 - 0.06 = 3.54 m."""
    from drone.model import build_model

    m = build_model(scene="course")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geomid = np.zeros(1, dtype=np.int32)
    direction = np.array([1.0, 0.0, 0.0])

    def hit_x(y, z):
        dist = mujoco.mj_ray(m, d, np.array([3.0, y, z]), direction, None, 1, -1, geomid)
        return None if dist < 0 else 3.0 + dist

    # Through the opening (|y|, |z - 1.2| < 0.4): nothing in the wall's slab.
    for y, z in [(0.0, 1.2), (0.35, 1.2), (-0.35, 1.2), (0.0, 1.55), (0.0, 0.85)]:
        x = hit_x(y, z)
        assert x is None or x > 3.66 + 1e-6, f"opening blocked at y={y}, z={z}: hit x={x}"
    # Wall around the opening.
    for y, z in [(0.0, 1.7), (0.0, 0.5), (0.7, 1.2), (-0.7, 1.2), (1.3, 2.3)]:
        x = hit_x(y, z)
        assert x is not None and abs(x - 3.54) < 1e-6, f"no wall at y={y}, z={z}: hit x={x}"


@pytest.mark.parametrize("name", ["geometric", "lqr"])
def test_O10_course(course_results, name):
    """O10: course, both controllers: success, zero wall contacts, max error < 0.3 m, final error
    < 5 cm, max tilt < 45 deg ("as stated": opening half-width 0.4 m minus the drone's 0.25 m
    half-span leaves 0.15 m per side; 0.3 m max error is a first, generous bar)."""
    log, met, mission = course_results[name]
    t = np.asarray(log.t)
    assert t[-1] >= mission.total_time - 0.0021, "run must cover the whole mission"
    assert int(np.sum(np.asarray(log.wall_contacts))) == 0, f"{name}: wall contacts in the log"
    assert int(met["wall_contacts"]) == 0, f"{name}: metrics wall_contacts = {met['wall_contacts']}"
    assert met["max_error"] < 0.3, f"{name}: max error {met['max_error']:.4f} m"
    assert met["final_error"] < 0.05, f"{name}: final error {met['final_error']:.4f} m"
    assert met["max_tilt_deg"] < 45.0, f"{name}: max tilt {met['max_tilt_deg']:.2f} deg"
    assert bool(met["success"]) is True, f"{name}: success is False ({met})"
    # The drone did go through: it ends past the wall near (5, 0, 1.2).
    assert np.asarray(log.p)[-1][0] > 3.6 + 0.25
