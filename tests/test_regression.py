"""Regression tests for bugs found in review (DEV_LOG)."""
import numpy as np


def test_B1_controller_sees_current_state():
    """B1: drone.sim.run must hand the controller the state at the logged time, not the one from a step earlier.

    With the air off and the motors off, semi-implicit Euler gives v_z = -g t exactly at every step, so a one-step
    lag would show up as an error of g dt = 0.0196 m/s. Tolerance 1e-9 m/s: exact arithmetic up to rounding."""
    from drone.model import build_model
    from drone.sim import run

    m = build_model("empty")
    m.opt.density, m.opt.viscosity = 0.0, 0.0
    log = run(None, model=m, p0=(0, 0, 2.0), duration=0.2, motors_off=True)
    assert np.max(np.abs(log.v[:, 2] + 9.81 * log.t)) < 1e-9


def test_R3_ground_contact_before_take_off_is_not_a_crash():
    """R3: SPEC section 2 counts ground contact only after take-off. Starting on the floor must not fail success.

    The centre of mass sits 0.054 m above the lowest collision box, so a COM height of 0.053 m starts in contact."""
    from drone.controllers.geometric import GeometricController
    from drone.model import build_model, params_from_model
    from drone.sim import metrics, run
    from drone.trajectory import Mission

    m = build_model("empty")
    P = params_from_model(m)
    log = run(GeometricController(P), Mission([((0, 0, 0.053), 0.5), ((0, 0, 1.0), 3.0), ((0, 0, 1.0), 2.0)]),
              model=m)
    assert log.ground_contacts[0] > 0, "the drone should start touching the floor"
    assert metrics(log)["ground_contacts"] == 0
