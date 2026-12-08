"""Read and set the drone's state (SPEC section 2). Position is the centre of mass."""
from dataclasses import dataclass

import mujoco
import numpy as np

from .model import BODY


@dataclass
class State:
    """Drone state.

    Attributes
    ----------
    p : ndarray (3,)  centre-of-mass position, world [m].
    v : ndarray (3,)  centre-of-mass velocity, world [m/s].
    R : ndarray (3, 3)  rotation body -> world.
    w : ndarray (3,)  angular velocity, body frame [rad/s].
    """

    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    w: np.ndarray


def get_state(model, data):
    """Return the current State.

    Call after mj_forward or mj_step1. After mj_step the kinematics (xipos, xmat, cvel) are from before the
    integration, i.e. one step old, while data.time has already advanced.
    """
    bid = model.body(BODY).id
    vel = np.zeros(6)
    # For a body, mj_objectVelocity reports (angular, linear) at the centre of mass; flag 0 = world axes.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
    R = data.xmat[bid].reshape(3, 3).copy()
    w = R.T @ vel[:3]
    return State(p=data.xipos[bid].copy(), v=vel[3:].copy(), R=R, w=w)


def set_state(model, data, p, v=None, R=None, w=None):
    """Place the drone with its centre of mass at `p` [m], velocity `v` [m/s], attitude `R`, body rate `w`."""
    p = np.asarray(p, float)
    v = np.zeros(3) if v is None else np.asarray(v, float)
    R = np.eye(3) if R is None else np.asarray(R, float)
    w = np.zeros(3) if w is None else np.asarray(w, float)
    bid = model.body(BODY).id
    jnt = model.body_jntadr[bid]
    qa, va = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.reshape(9))
    com_offset = R @ model.body_ipos[bid]
    data.qpos[qa:qa + 3] = p - com_offset
    data.qpos[qa + 3:qa + 7] = quat
    # Free-joint velocity is that of the body origin (world axes) plus angular velocity in body axes.
    w_world = R @ w
    data.qvel[va:va + 3] = v - np.cross(w_world, com_offset)
    data.qvel[va + 3:va + 6] = w
    mujoco.mj_forward(model, data)
