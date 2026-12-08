"""Stage 4 (faults, sweeps, PPO's other two versions): oracles X1-X10 of SPEC.md section 8.5.

Written from SPEC.md alone; ``drone/faults.py``, ``drone/sweep.py``, ``run_faults.py`` and the stage-4 changes to
``drone/sim.py``, ``drone/rl_env.py`` and ``drone/controllers/ppo.py`` were not read. Everything goes through the
public interfaces of SPEC sections 2 and 8: ``drone.sim.run(..., faults=, seed=, callback=)`` (``callback(model,
data)`` is called after every step), ``drone.faults.Faults``, ``drone.sweep.run_sweep`` / ``breaking_point`` and
``PPOController(params, model, history=1)``. ``FaultRuntime``'s methods are not fixed by the SPEC, so it is not
called directly.

Test choices not fixed by the SPEC (each documented where it is used):
- X1: a 2 s hover hold from (0.2, 0.1, 0.8) to (0, 0, 1), geometric controller, empty scene; every ``Log`` field
  compared exactly between "no faults argument", ``faults=None`` and ``faults=Faults()``.
- X3/X4: a controller returning a constant (or once-stepped) wrench; the command is ``log.T`` (SPEC 2: commanded
  thrusts) and the applied thrust of rotor i is ``data.actuator_force[i] * model.actuator_gear[i, 2]`` read in the
  callback (nominal gear z = 1). The gear factor is needed because MuJoCo's ``actuator_force`` is the scalar
  ``gain * ctrl`` and does not include the gear: scaling the gear, as SPEC 8.2 prescribes, leaves
  ``actuator_force`` unchanged (checked on the model: gear 0.5 -> actuator_force 3.0, qfrc_actuator z 10.5 for
  ctrl 3 on all rotors). The yaw torque ``actuator_force * gear[5]`` is checked too (SPEC 8.2: "thrust and its yaw
  torque").
- X4 (SPEC revised before results: exact discretisation T <- T + (T_cmd - T)(1 - exp(-dt/tau)), applied thrust
  starts at the first command): tau = 0.04 s and 0.0005 s (< dt/2); the command steps from m g to 1.3 m g at
  t = 0.1 s, and before the step the applied thrust must equal the command. Step indexing: the k-th step with the
  new command (k = 0, 1, ...) must match n = k + 1 (filter updated, then applied) or n = k throughout (filter
  state integrated after the force is computed, MuJoCo's ``dyntype=filter`` order). Both are the exact discrete
  filter; the SPEC does not say which step is n = 0. The tolerance (1e-9 relative) is unchanged.
- X5: a recording controller stores the state it is given; d = 0.02 s (10 steps) and 0.012 s (6 steps).
- X6: MuJoCo directly (no ``FaultRuntime``): ``model.opt.wind = (0, w, 0)`` on the course model's air, drone placed
  at hover pose at rest with ``set_state`` (which calls ``mj_forward``), horizontal drag read from the free joint's
  translational entries of ``data.qfrc_passive`` (MuJoCo puts fluid forces there; world frame for a free joint).
  This is "held fixed at hover, no gusts": there is no public way to switch gusts off in ``drone.sim.run``.
- X7: ``drone.sim.run`` with ``Faults(wind=3)`` for 1 s; the callback records ``model.opt.wind`` after every step
  (SPEC 8.2: wind is applied through ``opt.wind``).
- X8: geometric ``make_controller``, fault "payload", levels [0.0, 0.2], n_runs=2, processes=1, called twice.
- X9: ``models/ppo_many_drones.zip`` with ``PPOController(params, path)`` and ``models/ppo_memory.zip`` with
  ``PPOController(params, path, history=25)``, flying ``course_mission()`` on the course scene, no faults;
  missing model -> ``pytest.fail`` (never skipped, as for P6-P8).
"""

from dataclasses import fields, is_dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

from conftest import DT, REPO_ROOT, actuator_ids, free_dofadr, hover_mission

MANY_PATH = Path(REPO_ROOT) / "models" / "ppo_many_drones.zip"
MEMORY_PATH = Path(REPO_ROOT) / "models" / "ppo_memory.zip"


def _model(scene="empty"):
    from drone.model import build_model

    return build_model(scene)


def _params():
    from drone.model import params_from_model

    return params_from_model(_model())


def _faults(**kw):
    from drone.faults import Faults

    return Faults(**kw)


def _run(controller, mission, **kw):
    from drone.sim import run

    kw.setdefault("model", _model())
    return run(controller, mission, **kw)


class ConstantWrench:
    """Returns ``(f0, M)`` before ``t_step`` and ``(f1, M)`` from then on; records the states it is given."""

    def __init__(self, f0, f1=None, t_step=np.inf, M=(0.0, 0.0, 0.0)):
        self.f0, self.f1, self.t_step = float(f0), float(f0 if f1 is None else f1), t_step
        self.M = np.asarray(M, float)
        self.seen_p, self.seen_v = [], []
        self.calls = 0

    def reset(self):
        self.seen_p, self.seen_v = [], []
        self.calls = 0

    def compute(self, state, ref):
        self.seen_p.append(np.array(state.p, dtype=float, copy=True))
        self.seen_v.append(np.array(state.v, dtype=float, copy=True))
        # Time from the call count (one call per 2 ms step), so the step does not depend on what ``ref`` carries.
        t = self.calls * DT
        self.calls += 1
        return (self.f1 if t >= self.t_step - 1e-12 else self.f0), self.M.copy()


def _applied_recorder():
    """Callback recording, after every step, the applied thrust and yaw torque of rotors 1-4 and ``data.ctrl``."""
    rec = {"thrust": [], "yaw": [], "ctrl": []}

    def cb(model, data):
        ids = actuator_ids(model)
        F = np.array([data.actuator_force[a] for a in ids])
        rec["thrust"].append(F * np.array([model.actuator_gear[a, 2] for a in ids]))
        rec["yaw"].append(F * np.array([model.actuator_gear[a, 5] for a in ids]))
        rec["ctrl"].append(np.array([data.ctrl[a] for a in ids]))

    return rec, cb


def _log_fields(log):
    if is_dataclass(log):
        return {f.name: getattr(log, f.name) for f in fields(log)}
    return dict(vars(log))


def _assert_logs_identical(a, b):
    fa, fb = _log_fields(a), _log_fields(b)
    assert fa.keys() == fb.keys()
    for k in fa:
        if isinstance(fa[k], np.ndarray):
            np.testing.assert_array_equal(fa[k], fb[k], err_msg=f"Log.{k} differs")
        else:
            assert fa[k] == fb[k], f"Log.{k} differs"


# --------------------------------------------------------------------------------------------------
# X1: faults off means nothing changes
# --------------------------------------------------------------------------------------------------

def test_X1_zero_faults_identical_to_no_faults():
    """X1: ``Faults()`` gives a log identical (exact) to a run with no faults (no argument, and ``faults=None``)."""
    from drone.controllers.geometric import GeometricController

    params = _params()
    mission = hover_mission((0.0, 0.0, 1.0), hold=2.0)
    common = dict(p0=(0.2, 0.1, 0.8), duration=2.0)
    plain = _run(GeometricController(params), mission, model=_model(), **common)
    none = _run(GeometricController(params), mission, model=_model(), faults=None, **common)
    zero = _run(GeometricController(params), mission, model=_model(), faults=_faults(), **common)
    _assert_logs_identical(plain, none)
    _assert_logs_identical(plain, zero)


def test_faults_default_all_zero():
    """Supporting check of SPEC 8.2: every ``Faults`` field defaults to 0 (nominal)."""
    f = _faults()
    for name in ("payload", "motor_loss", "motor_lag", "sensor_delay", "wind"):
        assert getattr(f, name) == 0, name


# --------------------------------------------------------------------------------------------------
# X2: payload -> analytic steady-state offset of the proportional loop
# --------------------------------------------------------------------------------------------------

def test_X2_payload_steady_state_offset():
    """X2: geometric controller holding (0, 0, 1) with payload 0.2 settles at z_err = -0.2 m g / k_x (within 5%).

    Oracle: at steady state f = (1 + payload) m g = -k_x e_z + m g (nominal mass in the feedforward), so
    e_z = -payload m g / k_x. m, g nominal (``params``), k_x the controller's own z gain.
    """
    from drone.controllers.geometric import GeometricController

    params = _params()
    ctrl = GeometricController(params)
    kx_z = float(np.broadcast_to(np.asarray(ctrl.kx, float), 3)[2])
    payload = 0.2
    predicted = -payload * params.mass * params.g / kx_z
    log = _run(ctrl, hover_mission((0.0, 0.0, 1.0), hold=8.0), model=_model("empty"), p0=(0.0, 0.0, 1.0),
               faults=_faults(payload=payload), duration=8.0)
    z_err = float(log.p[-1, 2] - log.p_ref[-1, 2])
    assert abs(z_err - predicted) <= 0.05 * abs(predicted), (
        f"final z error {z_err:.5f} m vs predicted {predicted:.5f} m (5% = {0.05 * abs(predicted):.5f} m)")


# --------------------------------------------------------------------------------------------------
# X3: motor loss scales motor 1's gear
# --------------------------------------------------------------------------------------------------

def test_motor1_is_the_rear_right_rotor():
    """Supporting check of SPEC 8.2: motor 1 is the rotor at x = -0.14, y = -0.18 (relative to the body)."""
    m = _model()
    a = actuator_ids(m)[0]
    site = m.actuator_trnid[a, 0]
    np.testing.assert_allclose(m.site_pos[site][:2], [-0.14, -0.18], atol=1e-9)


@pytest.mark.parametrize("loss", [0.3, 0.6])
def test_X3_motor_loss_scales_motor1_only(loss):
    """X3: with constant commands, motor 1's applied thrust (and yaw torque) is (1 - loss) x the command and the
    other rotors' are unchanged, 1e-9 relative. Applied thrust = ``actuator_force * gear_z`` (see module notes)."""
    params = _params()
    nominal = _model()
    ids = actuator_ids(nominal)
    k_nom = np.array([nominal.actuator_gear[a, 5] for a in ids])
    rec, cb = _applied_recorder()
    log = _run(ConstantWrench(params.mass * params.g, M=(0.02, -0.01, 0.005)), hover_mission(hold=0.2),
               model=_model(), p0=(0.0, 0.0, 1.0), duration=0.1, faults=_faults(motor_loss=loss), callback=cb)
    cmd = np.asarray(log.T, float)
    assert len(rec["thrust"]) == len(cmd)
    scale = np.array([1.0 - loss, 1.0, 1.0, 1.0])
    for n in range(len(cmd)):
        np.testing.assert_allclose(rec["thrust"][n], scale * cmd[n], rtol=1e-9, atol=0,
                                   err_msg=f"applied thrust at step {n}")
        np.testing.assert_allclose(rec["yaw"][n], scale * k_nom * cmd[n], rtol=1e-9, atol=0,
                                   err_msg=f"applied yaw torque at step {n}")


# --------------------------------------------------------------------------------------------------
# X4: motor lag is the exact discrete first-order filter
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tau", [0.04, 0.0005])
def test_X4_motor_lag_step_response(tau):
    """X4: a step in commanded thrust gives applied thrust T0 + (T1 - T0)(1 - exp(-n dt/tau)), 1e-9 relative.

    Also SPEC 8.2: the applied thrust starts at the first command. tau = 0.0005 s < dt/2 is the case where the old
    forward-Euler form was unstable (DEV_LOG F5).
    """
    params = _params()
    t_step = 0.1
    mg = params.mass * params.g
    rec, cb = _applied_recorder()
    log = _run(ConstantWrench(mg, 1.3 * mg, t_step=t_step), hover_mission(hold=1.0), model=_model(),
               p0=(0.0, 0.0, 1.5), duration=0.4, faults=_faults(motor_lag=tau), callback=cb)
    cmd = np.asarray(log.T, float)
    applied = np.array(rec["thrust"])
    assert len(applied) == len(cmd)
    k0 = int(round(t_step / DT))
    T0, T1 = cmd[k0 - 1], cmd[k0]
    assert np.all(T1 > T0 + 0.5), "the commanded thrust did not step"
    np.testing.assert_array_equal(cmd[:k0], np.broadcast_to(T0, cmd[:k0].shape))
    np.testing.assert_array_equal(cmd[k0:], np.broadcast_to(T1, cmd[k0:].shape))
    # Starts at the first command: before the step the applied thrust is the (constant) command.
    np.testing.assert_allclose(applied[:k0], cmd[:k0], rtol=1e-9, atol=0,
                               err_msg="applied thrust does not start at the first command")
    k = np.arange(len(cmd) - k0)[:, None]
    after = applied[k0:]

    def expected(offset):
        return T0 + (T1 - T0) * (1.0 - np.exp(-(k + offset) * DT / tau))

    exp1, exp0 = expected(1), expected(0)
    ok1 = np.allclose(after, exp1, rtol=1e-9, atol=0)
    ok0 = np.allclose(after, exp0, rtol=1e-9, atol=0)
    assert ok1 or ok0, (
        "applied thrust is not the exact discrete first-order filter; first steps after the command step:\n"
        f"applied          {after[:4, 0]}\nexpected (n=k+1) {exp1[:4, 0]}\nexpected (n=k)   {exp0[:4, 0]}\n"
        f"max rel err {np.max(np.abs(after - exp1) / np.abs(exp1)):.3e} / {np.max(np.abs(after - exp0) / np.abs(exp0)):.3e}")


def test_X4_zero_lag_is_instant():
    """Supporting check of SPEC 8.2 (instant when tau = 0): applied thrust equals the command every step."""
    params = _params()
    mg = params.mass * params.g
    rec, cb = _applied_recorder()
    log = _run(ConstantWrench(mg, 1.3 * mg, t_step=0.05), hover_mission(hold=1.0), model=_model(),
               p0=(0.0, 0.0, 1.5), duration=0.1, faults=_faults(motor_lag=0.0), callback=cb)
    np.testing.assert_allclose(np.array(rec["thrust"]), np.asarray(log.T, float), rtol=1e-9, atol=0)


# --------------------------------------------------------------------------------------------------
# X5: sensor delay
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("delay", [0.02, 0.012])
def test_X5_sensor_delay(delay):
    """X5: the state passed to the controller at step n equals the true (logged) state at step n - d/dt, and the
    initial state until the buffer fills (exact)."""
    params = _params()
    d = int(round(delay / DT))
    ctrl = ConstantWrench(params.mass * params.g, M=(0.003, -0.002, 0.001))  # a slow drift, so states differ
    log = _run(ctrl, hover_mission((0.0, 0.0, 1.0), hold=1.0), model=_model(), p0=(0.1, -0.1, 1.0), duration=0.4,
               faults=_faults(sensor_delay=delay))
    seen_p, seen_v = np.array(ctrl.seen_p), np.array(ctrl.seen_v)
    true_p, true_v = np.asarray(log.p, float), np.asarray(log.v, float)
    assert len(seen_p) == len(true_p)
    assert not np.array_equal(true_p[0], true_p[d]), "the true state did not change; the test would be vacuous"
    for n in range(len(true_p)):
        j = max(n - d, 0)
        np.testing.assert_array_equal(seen_p[n], true_p[j], err_msg=f"position seen at step {n}")
        np.testing.assert_array_equal(seen_v[n], true_v[j], err_msg=f"velocity seen at step {n}")


# --------------------------------------------------------------------------------------------------
# X6: wind drag is close to quadratic
# --------------------------------------------------------------------------------------------------

def _drag_y_at_hover(wind):
    from drone.state import set_state

    model = _model("course")  # the model's own air (density, viscosity)
    model.opt.wind[:] = (0.0, wind, 0.0)
    data = mujoco.MjData(model)
    set_state(model, data, np.array([0.0, 0.0, 1.0]))  # level, at rest; calls mj_forward
    adr = free_dofadr(model)
    return float(data.qfrc_passive[adr + 1])


def test_X6_wind_drag_ratio():
    """X6: drone held at hover, no gusts: the horizontal drag at 4 m/s is 3-5x that at 2 m/s."""
    f2, f4 = _drag_y_at_hover(2.0), _drag_y_at_hover(4.0)
    assert f2 > 0 and f4 > 0, f"drag should push along +y with the wind: {f2}, {f4}"
    ratio = f4 / f2
    assert 3.0 <= ratio <= 5.0, f"drag ratio {ratio:.3f} (F(2) = {f2:.5f} N, F(4) = {f4:.5f} N)"


# --------------------------------------------------------------------------------------------------
# X7: gusts are seeded
# --------------------------------------------------------------------------------------------------

def _wind_history(seed):
    from drone.controllers.geometric import GeometricController

    winds = []
    _run(GeometricController(_params()), hover_mission((0.0, 0.0, 1.0), hold=2.0), model=_model(),
         p0=(0.0, 0.0, 1.0), duration=1.0, faults=_faults(wind=3.0), seed=seed,
         callback=lambda model, data: winds.append(np.array(model.opt.wind, copy=True)))
    return np.array(winds)


def test_X7_gusts_seeded():
    """X7: same seed gives identical wind (exact); different seeds give different wind."""
    a, b, c = _wind_history(1), _wind_history(1), _wind_history(2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c), "seeds 1 and 2 gave the same wind history"
    assert np.ptp(a, axis=0).max() > 0, "the wind never changes: no gusts"


# --------------------------------------------------------------------------------------------------
# X8: sweep reproducibility
# --------------------------------------------------------------------------------------------------

def _geometric_factory(params, mission, seed):
    from drone.controllers.geometric import GeometricController

    return GeometricController(params)


def test_X8_mini_sweep_reproducible():
    """X8: a 2-run, 2-level payload mini-sweep run twice gives identical results (exact)."""
    from drone.sweep import run_sweep

    a = run_sweep(_geometric_factory, "payload", [0.0, 0.2], 2)
    b = run_sweep(_geometric_factory, "payload", [0.0, 0.2], 2)
    assert len(a) == 4
    assert sorted((r["level"], r["seed"]) for r in a) == [(0.0, 0), (0.0, 1), (0.2, 0), (0.2, 1)]
    for r in a:
        for key in ("rms_error", "max_error", "final_error", "max_tilt_deg", "wall_contacts", "success"):
            assert key in r, f"result missing {key}"
    assert a == b


# --------------------------------------------------------------------------------------------------
# X9: the robust PPO versions still fly the nominal course
# --------------------------------------------------------------------------------------------------

def _require(path):
    if not path.is_file():
        pytest.fail(f"trained PPO model missing: {path} does not exist (SPEC 8.4). X9 fails rather than skips "
                    "without it (as P6-P8, SPEC 7.4).")
    return path


@pytest.mark.parametrize("path, history", [(MANY_PATH, 1), (MEMORY_PATH, 25)], ids=["many_drones", "memory"])
def test_X9_robust_ppo_flies_course(path, history):
    """X9: PPO many-drones and memory fly the nominal course: success, no wall contact, max error < 0.3 m."""
    from drone.controllers.ppo import PPOController
    from drone.sim import metrics
    from drone.trajectory import course_mission

    _require(path)
    params = _params()
    ctrl = PPOController(params, str(path)) if history == 1 else PPOController(params, str(path), history=history)
    m = metrics(_run(ctrl, course_mission(), model=_model("course")))
    assert m["success"], m
    assert m["wall_contacts"] == 0, m
    assert m["max_error"] < 0.3, m


# --------------------------------------------------------------------------------------------------
# X10: breaking-point helper
# --------------------------------------------------------------------------------------------------

def test_X10_breaking_point():
    """X10: [1, 1, 0.6, 0.4, 0.8] -> 3; [1, 1, 1] -> None (first level below 50%)."""
    from drone.sweep import breaking_point

    assert breaking_point([1, 1, 0.6, 0.4, 0.8]) == 3
    assert breaking_point([1, 1, 1]) is None


def test_breaking_point_exactly_half_is_not_below():
    """Supporting check of SPEC 8.3's definition: 50% exactly is not "below 50%"; the first level is index 0."""
    from drone.sweep import breaking_point

    assert breaking_point([1.0, 0.5, 0.4]) == 2
    assert breaking_point([0.2, 1.0]) == 0
