"""Closed-loop hover with both controllers: oracles O8 and O9."""

import numpy as np
import pytest

from conftest import hover_mission

TARGET = np.array([0.0, 0.0, 1.0])
P0 = (0.2, 0.1, 0.8)
DURATION = 5.0


@pytest.fixture(scope="module")
def hover_logs():
    """One 5 s hover-hold run per controller from (0.2, 0.1, 0.8) to (0, 0, 1) on the empty scene,
    shared by O8 and O9."""
    from drone.controllers.geometric import GeometricController
    from drone.controllers.lqr import LQRController
    from drone.model import build_model, params_from_model
    from drone.sim import run

    from conftest import GEOMETRIC_GAINS

    logs = {}
    for name in ("geometric", "lqr"):
        model = build_model(scene="empty")
        params = params_from_model(model)
        if name == "geometric":
            ctrl = GeometricController(params, **GEOMETRIC_GAINS)
        else:
            ctrl = LQRController(params, Q=None, R=None)
        logs[name] = (run(ctrl, hover_mission(TARGET, hold=DURATION), model=model, p0=P0, duration=DURATION), params)
    return logs


@pytest.mark.parametrize("name", ["geometric", "lqr"])
def test_O8_hover_hold_error(hover_logs, name):
    """O8: hover hold from (0.2, 0.1, 0.8) to (0, 0, 1), position error after 5 s < 2 cm for both
    controllers (well inside steady state). The error is taken at the last logged sample, which
    must be within one control period of t = 5 s."""
    log, _ = hover_logs[name]
    t = np.asarray(log.t)
    p = np.asarray(log.p)
    # The run starts at p0 (allowing one step of motion if the log records after stepping).
    assert np.linalg.norm(p[0] - np.asarray(P0)) < 1e-3
    assert t[-1] == pytest.approx(DURATION, abs=0.0021)
    err = np.linalg.norm(p[-1] - TARGET)
    assert err < 0.02, f"{name}: final error {err:.4f} m"


@pytest.mark.parametrize("name", ["geometric", "lqr"])
def test_O9_hover_thrust_sum(hover_logs, name):
    """O9: at steady hover the sum of commanded motor thrusts is within 1% of mg (small drag only).
    Steady hover is taken as the last 0.5 s of the 5 s run; every sample there must satisfy it."""
    log, params = hover_logs[name]
    t = np.asarray(log.t)
    T = np.asarray(log.T)
    assert T.shape[1] == 4
    mg = params.mass * params.g
    mask = t >= t[-1] - 0.5
    total = T[mask].sum(axis=1)
    worst = np.max(np.abs(total - mg)) / mg
    assert worst < 0.01, f"{name}: thrust sum off mg by up to {100 * worst:.3f}%"
