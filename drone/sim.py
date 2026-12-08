"""Run a controller through a mission in MuJoCo, log it, and score it (SPEC section 2)."""
import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .controllers.lqr import rpy_from_R
from .faults import FaultRuntime, Faults, apply_static, capture_nominal
from .mixer import thrusts_from_wrench
from .perception import (WALL_X, MultiStereoSensor, MultiWallReplanner, Opening, ReplannedMission, StereoSensor,
                         place_opening, place_openings)
from .model import BODY, build_model, params_from_model
from .state import get_state, set_state
from .trajectory import Mission, Ref


@dataclass
class Log:
    """Per-step record of a run (arrays indexed by step)."""

    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    rpy: np.ndarray
    p_ref: np.ndarray
    T: np.ndarray
    tilt_deg: np.ndarray
    wall_contacts: np.ndarray
    ground_contacts: np.ndarray
    phase: list = field(default_factory=list)


def _contact_counts(model, data, drone_geoms, wall_geoms, floor_geoms):
    wall = ground = 0
    for c in data.contact[:data.ncon]:
        g1, g2 = c.geom1, c.geom2
        if g1 in drone_geoms or g2 in drone_geoms:
            other = g2 if g1 in drone_geoms else g1
            wall += other in wall_geoms
            ground += other in floor_geoms
    return wall, ground


def run(controller, mission=None, model=None, p0=None, duration=None, motors_off=False, scene="course",
        callback=None, faults=None, seed=0, perception=None):
    """Fly `controller` along `mission` (or hold p0 if mission is None) and return a Log.

    With motors_off every rotor is commanded 0 N (used for the free-fall oracle). `callback(model, data)`,
    if given, is called after every step (used to render video frames). `faults` (drone.faults.Faults) change the
    true drone only: the mixer keeps the nominal params, like the controller (SPEC 8.1). `seed` seeds the gusts.
    `perception=(SensorSpec, Opening)` hides the opening at that position and lets the controllers learn it only
    through a stereo sensor and the shared re-planner (SPEC 9); `seed` then also seeds the sensor noise.
    """
    model = build_model(scene) if model is None else model
    params = params_from_model(model)  # nominal: what the controller and its mixer believe
    faults = Faults() if faults is None else faults
    if faults.any() or perception is not None:
        model = copy.deepcopy(model)  # never change the caller's model
    data = mujoco.MjData(model)
    if faults.any():
        apply_static(model, data, faults, capture_nominal(model))
    rt = FaultRuntime(model, faults, seed)
    if mission is None:
        start = np.asarray(p0 if p0 is not None else (0, 0, 1.0), float)
        mission = Mission([(start, duration or 1.0)])
    start = np.asarray(p0, float) if p0 is not None else mission.sample(0.0).p
    sensor, multi = None, False
    if perception is not None:
        spec, opening = perception
        multi = not isinstance(opening, Opening)  # a tuple of openings: course B (SPEC 10.7)
        if multi:
            place_openings(model, opening)
            mission = MultiWallReplanner(mission)
            sensor = MultiStereoSensor(spec, opening, seed, model.opt.timestep)
        else:
            place_opening(model, opening)
            mission = ReplannedMission(mission)
            sensor = StereoSensor(spec, opening, seed, model.opt.timestep)
        if hasattr(controller, "mission"):
            base_mission = controller.mission  # restored at the end so a reused controller is not left stale
            controller.mission = mission  # MPPI looks ahead along the re-planned path, not the base one
    set_state(model, data, start)
    if hasattr(controller, "reset"):
        controller.reset()  # stateful controllers (MPPI) start each flight fresh (stage 2 review R2)
    duration = mission.total_time if duration is None else duration
    n = int(round(duration / model.opt.timestep)) + 1

    bid = model.body(BODY).id
    drone_geoms = set(np.flatnonzero(model.geom_bodyid == bid).tolist())
    wall_geoms = {i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("wall")}
    floor_geoms = {i for i in range(model.ngeom) if model.geom(i).name == "floor"}

    rec = {k: [] for k in ("t", "p", "v", "rpy", "p_ref", "T", "tilt", "wall", "ground", "phase")}
    for k in range(n):
        # mj_step1 recomputes kinematics and contacts for the current qpos/qvel, so the controller sees the state at
        # time t, not the one from before the previous integration (review finding B1); mj_step2 then integrates.
        mujoco.mj_step1(model, data)
        t = data.time
        s = get_state(model, data)
        seen = rt.observe(s)  # sensor delay: the controller sees an older state; the log keeps the true one
        if sensor is not None and multi:
            changed = sensor.step(k, s.p)
            mission.tick(t, sensor.estimates)
            for i in changed:
                mission.update(t, i, sensor.estimates[i])
        elif sensor is not None and sensor.step(k, s.p):
            mission.update(t, sensor.estimate)
        ref = mission.sample(t)
        if motors_off:
            T = np.zeros(4)
        else:
            f, M = controller.compute(seen, ref)
            T = thrusts_from_wrench(params, f, M)
        wall, ground = _contact_counts(model, data, drone_geoms, wall_geoms, floor_geoms)
        rec["t"].append(t); rec["p"].append(s.p); rec["v"].append(s.v); rec["rpy"].append(rpy_from_R(s.R))
        rec["p_ref"].append(ref.p); rec["T"].append(T)
        rec["tilt"].append(np.degrees(np.arccos(np.clip(s.R[2, 2], -1, 1))))
        rec["wall"].append(wall); rec["ground"].append(ground); rec["phase"].append(mission.phase(t))
        data.ctrl[:] = rt.motors(T)  # motor lag acts between the command and the rotor
        rt.wind(model)
        mujoco.mj_step2(model, data)
        if callback is not None:
            callback(model, data)
    if sensor is not None and hasattr(controller, "mission"):
        controller.mission = base_mission
    a = {k: np.array(v) for k, v in rec.items() if k != "phase"}
    return Log(t=a["t"], p=a["p"], v=a["v"], rpy=a["rpy"], p_ref=a["p_ref"], T=a["T"], tilt_deg=a["tilt"],
               wall_contacts=a["wall"], ground_contacts=a["ground"], phase=rec["phase"])


def metrics(log, opening=None):
    """Score a run: tracking error [m], tilt [deg], contacts, and the proposal's success rule.

    With an `opening` (SPEC 9), also the miss at the wall: drone y - y_o and z - z_o at the first step with x >= 3.6
    (NaN if it never gets there).
    """
    err = np.linalg.norm(log.p - log.p_ref, axis=1)
    per_phase = {}
    for name in dict.fromkeys(log.phase):
        mask = np.array([ph == name for ph in log.phase])
        per_phase[name] = float(np.sqrt(np.mean(err[mask] ** 2)))
    out = {
        "rms_error": float(np.sqrt(np.mean(err ** 2))),
        "max_error": float(err.max()),
        "final_error": float(err[-1]),
        "max_tilt_deg": float(log.tilt_deg.max()),
        "wall_contacts": int(log.wall_contacts.sum()),
        # ground contact only counts after take-off: from the first step with no ground contact (review finding R3)
        "ground_contacts": int(log.ground_contacts[int(np.argmax(log.ground_contacts == 0)):].sum()),
        "rms_by_phase": per_phase,
    }
    if isinstance(opening, Opening):
        past = np.flatnonzero(log.p[:, 0] >= WALL_X)
        out["miss_y"] = float(log.p[past[0], 1] - opening.y) if past.size else float("nan")
        out["miss_z"] = float(log.p[past[0], 2] - opening.z) if past.size else float("nan")
    elif opening is not None:  # course B: per-wall misses and walls passed before the first wall contact
        hit = np.flatnonzero(log.wall_contacts > 0)
        t_hit = hit[0] if hit.size else len(log.t)
        passed = 0
        for i, op in enumerate(opening, 1):
            past = np.flatnonzero(log.p[:, 0] >= op.x)
            out[f"miss_y_{i}"] = float(log.p[past[0], 1] - op.y) if past.size else float("nan")
            out[f"miss_z_{i}"] = float(log.p[past[0], 2] - op.z) if past.size else float("nan")
            passed += bool(past.size and past[0] < t_hit)
        out["walls_passed"] = passed
    out["success"] = bool(out["wall_contacts"] == 0 and out["ground_contacts"] == 0
                          and out["max_error"] < 1.0 and out["max_tilt_deg"] < 90.0)
    return out
