"""Load the Skydio X2 drone and the course scene, and read its physical parameters (SPEC section 2)."""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SCENES = {"empty": ASSETS / "scene_empty.xml", "course": ASSETS / "scene_course.xml",
          "course_b": ASSETS / "scene_course_b.xml"}
BODY = "x2"
MOTORS = ("thrust1", "thrust2", "thrust3", "thrust4")


@dataclass(frozen=True)
class DroneParams:
    """Physical parameters the controllers are allowed to know.

    Attributes
    ----------
    mass : float
        Total mass [kg].
    J : ndarray, shape (3, 3)
        Inertia about the centre of mass, body frame [kg m^2].
    g : float
        Gravity [m/s^2], positive.
    r : ndarray, shape (4, 2)
        Rotor x, y positions relative to the centre of mass, body frame [m].
    k : ndarray, shape (4,)
        Yaw moment per newton of thrust for each rotor [m], from the actuator gear.
    t_min, t_max : float
        Thrust limits per rotor [N].
    """

    mass: float
    J: np.ndarray
    g: float
    r: np.ndarray
    k: np.ndarray
    t_min: float
    t_max: float


def build_model(scene="course", timestep=0.002):
    """Build the MuJoCo model for `scene` ("empty" or "course") with the given timestep [s]."""
    if scene not in SCENES:
        raise ValueError(f"scene must be one of {sorted(SCENES)}, got {scene!r}")
    model = mujoco.MjModel.from_xml_path(str(SCENES[scene]))
    # x2.xml ships with a 10 ms step; 2 ms keeps the 500 Hz controller and integration error small.
    model.opt.timestep = timestep
    return model


def params_from_model(model):
    """Read mass, inertia, rotor geometry and thrust limits from the compiled model."""
    bid = model.body(BODY).id
    mass = float(model.body_mass[bid])
    # body_inertia is principal, in the inertial frame rotated by body_iquat relative to the body frame.
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[bid])
    rot = rot.reshape(3, 3)
    J = rot @ np.diag(model.body_inertia[bid]) @ rot.T
    com = model.body_ipos[bid]
    r, k, lo, hi = [], [], [], []
    for name in MOTORS:
        act = model.actuator(name)
        site = model.site_pos[act.trnid[0]]
        r.append(site[:2] - com[:2])
        k.append(act.gear[5])
        lo.append(act.ctrlrange[0])
        hi.append(act.ctrlrange[1])
    return DroneParams(mass=mass, J=J, g=float(-model.opt.gravity[2]), r=np.array(r), k=np.array(k),
                       t_min=float(max(lo)), t_max=float(min(hi)))
