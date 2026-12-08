"""Shared fixtures for the stage-1 tests.

Written from SPEC.md alone (sections 1, 2 and 4); the implementation under ``drone/`` was not read.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

G = 9.81  # SPEC section 1
MASS = 1.325  # SPEC section 1
HOVER_KEYFRAME_THRUST = 3.2495625  # assets/skydio_x2/x2.xml, keyframe "hover"
DT = 0.002  # SPEC section 1

# Test choice, not fixed by the SPEC: geometric-controller gains (Lee et al., 2010).
# Position loop: kx = 8 m, kv = 4 m gives omega_n = 2.83 rad/s, zeta = 0.71 per axis.
# Attitude loop: with the model's body inertia (Jxx 0.037, Jyy 0.025, Jzz 0.061 kg m^2),
# kR = 3 N m/rad and kw = 0.5 N m s/rad give omega_n of 7-11 rad/s and zeta of 0.6-0.9,
# i.e. the attitude loop is about 3-4 times faster than the position loop.
GEOMETRIC_GAINS = dict(kx=8.0 * MASS, kv=4.0 * MASS, kR=3.0, kw=0.5)


def actuator_ids(model):
    """Indices of the four rotor actuators in the order thrust1..thrust4.

    Looks the actuators up by name (allowing a prefix added when the drone is attached to a
    scene); falls back to the first four actuators, which is the order in x2.xml.
    """
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(model.nu)]
    ids = []
    for k in range(1, 5):
        match = [i for i, n in enumerate(names) if n.endswith(f"thrust{k}")]
        if len(match) != 1:
            return list(range(4))
        ids.append(match[0])
    return ids


def drone_body_id(model):
    """Body id of the drone: the body that owns the (only) free joint."""
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1, "expected exactly one free joint (the drone)"
    return int(model.jnt_bodyid[free[0]])


def free_dofadr(model):
    """Address of the drone's free joint in qvel/qacc."""
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    return int(model.jnt_dofadr[free[0]])


def set_thrusts(model, data, T):
    """Write rotor thrusts T (N, order rotor 1..4) into data.ctrl."""
    data.ctrl[:] = 0.0
    for i, a in enumerate(actuator_ids(model)):
        data.ctrl[a] = T[i]


def hover_mission(target=(0.0, 0.0, 1.0), hold=5.0):
    """Constant-reference mission at ``target``.

    The SPEC's ``Mission(segments)`` "starts from the first target"; giving every segment the same
    target makes the reference constant whatever the first segment's duration means.
    """
    from drone.trajectory import Mission

    target = tuple(float(x) for x in target)
    return Mission([(target, 0.0), (target, hold)])


@pytest.fixture(scope="session")
def empty_model():
    from drone.model import build_model

    return build_model(scene="empty")


@pytest.fixture(scope="session")
def params(empty_model):
    from drone.model import params_from_model

    return params_from_model(empty_model)


@pytest.fixture
def make_controller(params):
    """Factory: ``make_controller("geometric" | "lqr")``."""

    def _make(name):
        if name == "geometric":
            from drone.controllers.geometric import GeometricController

            # Review finding R2: test the default gains, which are the ones run_course.py reports.
            return GeometricController(params)
        if name == "lqr":
            from drone.controllers.lqr import LQRController

            return LQRController(params, Q=None, R=None)
        raise ValueError(name)

    return _make


def as_array(x):
    return np.asarray(x, dtype=float)
