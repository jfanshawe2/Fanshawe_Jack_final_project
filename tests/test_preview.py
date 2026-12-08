"""Stage 5 (preview and weather): oracles W1-W12 of SPEC.md section 9.7 and W13-W18 of section 9.10 (v2).

Written from SPEC.md alone (sections 1, 2, 8 and 9; interfaces of 9.8,
clarifications of 9.9, estimator and planner v2 of 9.10) and ``assets/scene_course.xml``; nothing under
``drone/`` and no top-level script was read. ``drone.perception`` is imported inside each test so that collection
works before the module exists.

Test choices not fixed by the SPEC (each documented where it is used):
- W1: the fresh course model gives the "unchanged" reference values. A box geom's bounding radius is taken to be
  ``norm(geom_size)`` (MuJoCo's own rule for boxes). Box half-sizes not named in 9.1 (the y half-size of every box,
  the z half-size of the left and right boxes) are not checked; only the faces 9.1 names are.
- W2/W3/W5/W6: ``StereoSensor`` is driven directly with a hand-made drone position, one ``step`` call per simulation
  step, k = 0, 1, 2, ...
- W5: the drone sits out of range until an entry step, then in range. The first in-range frame is the first
  k >= entry with k % 17 == 0; the estimate must appear exactly 20 steps later (round(0.040 / 0.002)).
- W6: ``n_frames`` is read as "in-range frames captured, dropped ones included", so n_frames = 10,000 and the
  fraction dropped is ``n_dropped / n_frames``.
- W7/W8: ``ReplannedMission(course_mission())`` driven by hand: a first re-plan at t = 2.0 s (offset at rest), a
  second at t = 9.0 s, before the first deadline (about 11.4 s), when the offset has non-zero rate and acceleration.
  "Just before and after" is the old plan and the new plan evaluated at the same re-plan instant (``sample(t)``
  before and after ``update(t, ...)``); a finite time offset would add v*dt >> 1e-9. The second re-plan also
  satisfies the v2 rules of 9.10 (7 s after the first, 2.4 s before its deadline, a 58 cm move), so it happens.
- W13-W15 (v2 estimator): 9.8 gives no way to feed the sensor a chosen frame, so frames are injected by replacing
  ``measure`` on the sensor instance; this assumes ``step`` takes each frame from ``self.measure(rel)``. W15 reads
  Sigma_m as the filter covariance after one accepted frame (P = Lambda^-1 = Sigma_m), under the attribute ``P``
  (or ``covariance``/``cov``), and recovers the measured (u, v, d) from the injected (x, y, z).
- W16/W17 (v2 re-planner): ``ReplannedMission`` driven by hand, as for W7/W8.
- W18: ``drone.sim.run`` per seed; the reference acceleration offset is the 2 ms second difference of the logged
  reference offset (no public accessor for the run's reference acceleration; the geometric controller has no
  ``mission`` attribute through which ``run`` would expose the wrapped mission).

Updated for v2 (SPEC 9.10), intent and tolerances unchanged: ``test_replanner_deadline_rule`` now expects
T = max(t_d - t, 0.15 s, T_a) (one case per binding term; the late case was t + 0.15 s under v1);
``test_replanner_ignores_sub_millimetre_change`` became ``test_replanner_ignores_small_change`` (1 cm threshold:
0.5 mm and 9 mm do not re-plan, 2 cm does; was 2 mm). W12's file layout and labels are fixed by 9.9.
- W9: the default ``GeometricController`` on the course scene. Every field of the stage-1 log must be present in the
  blind log and equal exactly (the stage-5 log may carry extra fields).
- W10: clear weather (noise, dropout-free, 40 ms latency) so the noise stream is exercised; 3 s of the course.
- W11: ``run_preview_sweep`` with ``processes=1``; ``make_controller(params, mission, seed)`` as for ``run_sweep``.
- W12: reads ``results/preview.json`` ({controller: [rows]}, labels such as "0.25", SPEC 9.9; ``_load_preview_rows``
  also tolerates a wrapped or flat layout). Missing file -> fail.
"""

import json
import re
from dataclasses import fields, is_dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

from conftest import DT, REPO_ROOT

PREVIEW_JSON = Path(REPO_ROOT) / "results" / "preview.json"

F_PX = 337.0  # SPEC 9.2
BASELINE = 0.05  # SPEC 9.2
FRAME_STEPS = 17  # SPEC 9.2
WALL_X = 3.6  # SPEC 9.1
HALF = 0.4  # SPEC 9.1
WALL_TOP = 2.4  # SPEC 9.1 / section 2
MARGIN = 0.35  # SPEC 9.4: half-span plus margin
WALL_GEOMS = ("wall_bottom", "wall_top", "wall_left", "wall_right")


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def _course_model():
    from drone.model import build_model

    return build_model(scene="course")


def _params():
    from drone.model import build_model, params_from_model

    return params_from_model(build_model(scene="empty"))


def _geom(model, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"geom {name} not found in the course model"
    return gid


def _box(model, name):
    """(pos, size, rbound) copies of a wall box."""
    g = _geom(model, name)
    return model.geom_pos[g].copy(), model.geom_size[g].copy(), float(model.geom_rbound[g])


def _log_fields(log):
    if is_dataclass(log):
        return {f.name: getattr(log, f.name) for f in fields(log)}
    return dict(vars(log))


def _assert_log_contains(reference, other):
    """Every field of ``reference`` exists in ``other`` and is exactly equal."""
    fr, fo = _log_fields(reference), _log_fields(other)
    missing = set(fr) - set(fo)
    assert not missing, f"fields missing from the stage-5 log: {missing}"
    for k, v in fr.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(fo[k], v, err_msg=f"Log.{k} differs")
        else:
            assert fo[k] == v, f"Log.{k} differs"


def _assert_logs_identical(a, b):
    fa, fb = _log_fields(a), _log_fields(b)
    assert fa.keys() == fb.keys()
    _assert_log_contains(a, b)


def _geometric(params, mission=None, seed=0):
    from drone.controllers.geometric import GeometricController

    return GeometricController(params)


def _lqr(params, mission=None, seed=0):
    from drone.controllers.lqr import LQRController

    return LQRController(params, Q=None, R=None)


def _offset(mission, base, t):
    """(o, o_dot, o_ddot) of the re-planned mission relative to the base mission at time t, each (3,)."""
    r, b = mission.sample(t), base.sample(t)
    return (np.asarray(r.p, float) - np.asarray(b.p, float),
            np.asarray(r.v, float) - np.asarray(b.v, float),
            np.asarray(r.a, float) - np.asarray(b.a, float))


def _pva(mission, t):
    r = mission.sample(t)
    return np.asarray(r.p, float).copy(), np.asarray(r.v, float).copy(), np.asarray(r.a, float).copy()


def _time_nominal_x_reaches(base, x_target, lo=0.0, hi=None):
    """First time the base reference x reaches ``x_target`` (bisection; x is non-decreasing on the course)."""
    hi = base.total_time if hi is None else hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(base.sample(mid).p[0]) < x_target:
            lo = mid
        else:
            hi = mid
    return hi


# --------------------------------------------------------------------------------------------------
# W1: place_opening geometry
# --------------------------------------------------------------------------------------------------

def test_W1_place_opening_geometry():
    """W1: ``place_opening`` at (y_o, z_o) = (0.3, 1.35): the faces around the opening are at y_o +/- 0.4 and
    z_o +/- 0.4, the left/right boxes shift by y_o and sit at z_o, top/bottom are centred at y_o, the bottom box
    starts at z = 0 and the top box ends at z = 2.4, each box keeps its x position and x half-thickness, and its
    bounding radius matches its new size. Tolerance 1e-12 m: exact geometry (SPEC 9.7)."""
    from drone.perception import Opening, place_opening

    tol = 1e-12
    y_o, z_o = 0.3, 1.35
    before = _course_model()
    model = _course_model()
    place_opening(model, Opening(y_o, z_o))

    old = {n: _box(before, n) for n in WALL_GEOMS}
    new = {n: _box(model, n) for n in WALL_GEOMS}
    for n in WALL_GEOMS:
        (p0, s0, _), (p1, s1, rb) = old[n], new[n]
        assert abs(p1[0] - p0[0]) <= tol, f"{n}: wall x position moved"
        assert abs(s1[0] - s0[0]) <= tol, f"{n}: wall thickness changed"
        assert abs(rb - float(np.linalg.norm(s1))) <= tol, f"{n}: geom_rbound {rb} != |size| {np.linalg.norm(s1)}"

    (pl, sl, _), (pr, sr, _) = new["wall_left"], new["wall_right"]
    (pb, sb, _), (pt, st, _) = new["wall_bottom"], new["wall_top"]
    # Faces around the opening.
    assert abs((pl[1] - sl[1]) - (y_o + HALF)) <= tol, "left box inner face not at y_o + 0.4"
    assert abs((pr[1] + sr[1]) - (y_o - HALF)) <= tol, "right box inner face not at y_o - 0.4"
    assert abs((pb[2] + sb[2]) - (z_o - HALF)) <= tol, "bottom box top face not at z_o - 0.4"
    assert abs((pt[2] - st[2]) - (z_o + HALF)) <= tol, "top box bottom face not at z_o + 0.4"
    # Outer extents and placement (SPEC 9.1).
    assert abs(pb[2] - sb[2]) <= tol, "bottom box does not start at z = 0"
    assert abs((pt[2] + st[2]) - WALL_TOP) <= tol, "top box does not end at z = 2.4"
    assert abs(pb[1] - y_o) <= tol and abs(pt[1] - y_o) <= tol, "top/bottom boxes not centred at y_o"
    assert abs(pl[2] - z_o) <= tol and abs(pr[2] - z_o) <= tol, "left/right boxes not at height z_o"
    assert abs(pl[1] - (old["wall_left"][0][1] + y_o)) <= tol, "left box not shifted by y_o"
    assert abs(pr[1] - (old["wall_right"][0][1] + y_o)) <= tol, "right box not shifted by y_o"


def test_W1_nominal_opening_leaves_scene_unchanged():
    """Supporting check of W1 / SPEC 9.1: placing the opening at the nominal (0, 1.2) reproduces the stage-1 wall
    (pos, size, rbound) within 1e-12 m, the W1 tolerance."""
    from drone.perception import Opening, place_opening

    before = _course_model()
    model = _course_model()
    place_opening(model, Opening(0.0, 1.2))
    for n in WALL_GEOMS:
        p0, s0, r0 = _box(before, n)
        p1, s1, r1 = _box(model, n)
        np.testing.assert_allclose(p1, p0, atol=1e-12, rtol=0, err_msg=f"{n} pos")
        np.testing.assert_allclose(s1, s0, atol=1e-12, rtol=0, err_msg=f"{n} size")
        assert abs(r1 - r0) <= 1e-12, f"{n} rbound"


def test_opening_centre_and_constants():
    """Supporting check of SPEC 9.8: ``Opening(y, z).centre`` is [3.6, y, z] and the module constants match 9.8."""
    from drone import perception as P

    np.testing.assert_array_equal(P.Opening(0.3, 1.35).centre, np.array([3.6, 0.3, 1.35]))
    assert (P.WALL_X, P.HALF, P.NOMINAL_Z, P.F_PX, P.BASELINE, P.FRAME_STEPS) == (3.6, 0.4, 1.2, 337.0, 0.05, 17)
    assert P.perfect(5.0) == P.SensorSpec(5.0)
    assert P.perfect(5.0).sigma_d == 0.0 and P.perfect(5.0).p_drop == 0.0 and P.perfect(5.0).latency == 0.0


def test_weather_table():
    """Supporting check of SPEC 9.3: ``WEATHER`` holds the six levels with (D, sigma_d, p_drop, L) as tabled; exact
    (the values are definitions)."""
    from drone.perception import WEATHER

    table = {
        "clear": (8, 0.1, 0.0, 0.040),
        "rain": (6, 0.3, 0.10, 0.050),
        "fog": (6, 0.3, 0.05, 0.040),
        "dense_fog": (4, 0.5, 0.15, 0.050),
        "smoke": (2.5, 1.0, 0.30, 0.060),
        "night_lit": (3, 1.0, 0.20, 0.070),
    }
    assert set(WEATHER) == set(table)
    for name, (D, sd, pd, L) in table.items():
        s = WEATHER[name]
        assert (s.D, s.sigma_d, s.p_drop) == (D, sd, pd), name
        assert abs(s.latency - L) <= 1e-12, f"{name}: latency {s.latency} s"


# --------------------------------------------------------------------------------------------------
# W2, W3: perfect sensor in and out of range
# --------------------------------------------------------------------------------------------------

def test_W2_perfect_sensor_first_estimate_is_true_centre():
    """W2: perfect sensor (no noise, no latency) with the opening in range: the first estimate equals the true
    centre within 1e-12 m (no noise; only back-projection round-off). With zero latency the frame captured at step
    0 is the estimate of step 0, so ``step`` returns True there."""
    from drone.perception import Opening, StereoSensor, perfect

    opening = Opening(0.3, 1.35)
    sensor = StereoSensor(perfect(8.0), opening, seed=0)
    p = np.array([0.4, -0.1, 1.0])  # dx = 3.2 m <= D, dy = 0.4, dz = 0.35
    assert sensor.estimate is None
    changed = sensor.step(0, p)
    assert changed
    assert sensor.estimate is not None
    np.testing.assert_allclose(np.asarray(sensor.estimate, float), opening.centre, atol=1e-12, rtol=0)


@pytest.mark.parametrize("x_drone, D", [(3.6 - 2.5, 2.0), (3.6, 8.0), (4.1, 8.0)],
                         ids=["dx_beyond_D", "dx_zero", "dx_negative"])
def test_W3_out_of_range_no_frame_no_estimate(x_drone, D):
    """W3: out of range (dx > D, dx = 0, dx < 0): over 100 steps (6 frame slots) no frame is captured and no
    estimate exists; exact (definition 0 < dx <= D)."""
    from drone.perception import Opening, StereoSensor, perfect

    sensor = StereoSensor(perfect(D), Opening(0.1, 1.1), seed=0)
    p = np.array([x_drone, 0.0, 1.2])
    changed = [bool(sensor.step(k, p)) for k in range(100)]
    assert not any(changed)
    assert sensor.estimate is None
    assert sensor.n_frames == 0
    assert sensor.n_dropped == 0


def test_W3_boundary_dx_equal_D_is_in_range():
    """Supporting check of W3's definition 0 < dx <= D: at dx = D exactly the frame is captured (exact)."""
    from drone.perception import Opening, StereoSensor, perfect

    x_drone = 1.0
    sensor = StereoSensor(perfect(WALL_X - x_drone), Opening(0.0, 1.2), seed=0)
    sensor.step(0, np.array([x_drone, 0.0, 1.2]))
    assert sensor.n_frames == 1
    assert sensor.estimate is not None


def test_W3_frames_only_every_17_steps():
    """Supporting check of SPEC 9.2/9.8: frames are captured only when k % 17 == 0 (exact): 100 in-range steps give
    frames at k = 0, 17, 34, 51, 68, 85, i.e. 6 frames."""
    from drone.perception import Opening, StereoSensor, perfect

    sensor = StereoSensor(perfect(8.0), Opening(0.0, 1.2), seed=0)
    counts = []
    for k in range(100):
        sensor.step(k, np.array([0.0, 0.0, 1.2]))
        counts.append(sensor.n_frames)
    expected = [len([j for j in range(k + 1) if j % FRAME_STEPS == 0]) for k in range(100)]
    assert counts == expected


# --------------------------------------------------------------------------------------------------
# W4: stereo depth noise
# --------------------------------------------------------------------------------------------------

def test_W4_depth_noise_std():
    """W4 (STAT, seeded): 20,000 ``measure`` calls at rel = (2, 0, 0) m with sigma_d = 0.3 px: the std of x_hat
    equals z^2 sigma_d / (f b) = 4 * 0.3 / (337 * 0.05) = 0.0712 m within 5%. Why 5%: the std estimate's standard
    error is 0.5% at n = 20,000, and 5% also absorbs the second-order bias of 1/d_hat. Seed 0 makes it
    deterministic."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    sensor = StereoSensor(SensorSpec(8.0, sigma_d=0.3), Opening(0.0, 1.2), seed=0)
    rel = np.array([2.0, 0.0, 0.0])
    xs = []
    for _ in range(20_000):
        m = sensor.measure(rel)
        if m is not None:
            xs.append(float(m[0]))
    # d = f b / dx = 8.4 px is 28 sigma from zero, so no frame should be discarded.
    assert len(xs) == 20_000
    expected = 2.0 ** 2 * 0.3 / (F_PX * BASELINE)
    assert abs(expected - 0.0712) < 1e-4
    std = float(np.std(xs, ddof=1))
    assert abs(std - expected) <= 0.05 * expected, f"std(x_hat) = {std:.5f} m vs {expected:.5f} m (5%)"


# --------------------------------------------------------------------------------------------------
# W5: latency
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("entry_step, first_frame", [(0, 0), (5, 17), (34, 34)])
def test_W5_latency_40ms_is_20_steps(entry_step, first_frame):
    """W5: with L = 40 ms (dt = 2 ms) the first estimate appears exactly 20 steps after the first in-range frame;
    exact (40 ms / 2 ms). The drone enters range at ``entry_step``; the first in-range frame is the first
    k >= entry_step with k % 17 == 0 (0, 17 and 34 here). No noise or dropout, so every in-range frame arrives."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    D = 8.0
    sensor = StereoSensor(SensorSpec(D, latency=0.040), Opening(0.2, 1.3), seed=0, dt=DT)
    out_of_range = np.array([WALL_X - D - 0.5, 0.0, 1.2])
    in_range = np.array([WALL_X - 2.0, 0.0, 1.2])
    arrival = first_frame + 20
    first_change = None
    for k in range(arrival + 30):
        changed = sensor.step(k, out_of_range if k < entry_step else in_range)
        if k < arrival:
            assert sensor.estimate is None, f"estimate already present at step {k} (expected first at {arrival})"
        if changed and first_change is None:
            first_change = k
    assert first_change == arrival
    assert sensor.estimate is not None


# --------------------------------------------------------------------------------------------------
# W6: dropout
# --------------------------------------------------------------------------------------------------

def test_W6_dropout_fraction():
    """W6 (STAT, seeded): p_drop = 0.3 over 10,000 in-range frames: n_dropped / n_frames = 0.3 +/- 0.014, i.e.
    3 binomial standard errors (0.0046 each). Seed 0 makes it deterministic. 170,000 steps of 2 ms, one frame
    every 17 steps."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    sensor = StereoSensor(SensorSpec(8.0, p_drop=0.3), Opening(0.0, 1.2), seed=0)
    p = np.array([1.0, 0.0, 1.2])
    for k in range(10_000 * FRAME_STEPS):
        sensor.step(k, p)
    assert sensor.n_frames == 10_000
    frac = sensor.n_dropped / sensor.n_frames
    assert abs(frac - 0.3) <= 0.014, f"fraction dropped {frac:.4f}"


# --------------------------------------------------------------------------------------------------
# W13-W15: estimator v2 (range gate, outlier gate and recovery, frame covariance)
# --------------------------------------------------------------------------------------------------

CHI2_GATE = 14.16  # SPEC 9.10


def _inject(sensor, frames):
    """Make ``sensor.step`` see the relative measurements in ``frames`` (a list, consumed in order).

    Uses the only public measurement entry point, ``measure(rel)`` (SPEC 9.8), replaced on the instance. Entries
    that are None fall through to the sensor's own noisy ``measure``. Assumes ``step`` takes its frames from
    ``self.measure`` (see the module notes).
    """
    original = sensor.measure
    queue = list(frames)

    def fake(rel):
        item = queue.pop(0) if queue else None
        return original(rel) if item is None else np.asarray(item, float)

    sensor.measure = fake
    return queue


def _require_consumed(queue, upto=0):
    """Fail clearly if ``step`` did not take its frames from ``measure`` (the injection route of ``_inject``)."""
    if len(queue) > upto:
        pytest.fail(f"StereoSensor.step did not call self.measure for {len(queue) - upto} injected frame(s): this "
                    "test needs a public way to feed a chosen frame (SPEC 9.8 names only measure(rel))")


def _step_frame(sensor, frame_index, p):
    """Run the 17 simulation steps of frame ``frame_index`` (its capture step first); True if the estimate changed
    on any of them."""
    k0 = frame_index * FRAME_STEPS
    return any(bool(sensor.step(k, p)) for k in range(k0, k0 + FRAME_STEPS))


def _covariance(sensor):
    """The filter covariance P = Lambda^-1 (SPEC 9.10). The attribute name is not fixed by 9.8; ``P`` or
    ``covariance`` are accepted."""
    for name in ("P", "covariance", "cov"):
        if hasattr(sensor, name):
            value = getattr(sensor, name)
            return None if value is None else np.asarray(value, float)
    pytest.fail("StereoSensor exposes no covariance attribute (tried P, covariance, cov); SPEC 9.10 defines P = "
                "Lambda^-1 but 9.8 gives it no name")


def _back_project(uvd):
    """SPEC 9.10: (x, y, z) = (f b / d, u b / d, v b / d)."""
    u, v, d = uvd
    return np.array([F_PX * BASELINE / d, u * BASELINE / d, v * BASELINE / d])


def _uvd_from_rel(m):
    """Inverse of the back-projection: the (u, v, d) a sensor measured when it reports relative position m."""
    x, y, z = m
    return np.array([F_PX * y / x, F_PX * z / x, F_PX * BASELINE / x])


@pytest.mark.parametrize("has_estimate", [False, True], ids=["first_frame", "after_good_frame"])
def test_W13_range_gate(has_estimate):
    """W13: with D = 3 m, a frame whose measured x_hat = 6 m is discarded: n_rejected += 1 and the estimate is
    unchanged (None if it is the first frame); exact (definition). sigma_d = 0.3 px so the filter (and its gates)
    is on; the drone is 2.5 m from the opening, in range. The 6 m frame is injected through ``measure``."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    opening = Opening(0.1, 1.25)
    sensor = StereoSensor(SensorSpec(3.0, sigma_d=0.3), opening, seed=0)
    p = np.array([WALL_X - 2.5, 0.0, 1.2])
    rel = opening.centre - p
    far = np.array([6.0, rel[1] * 6.0 / rel[0], rel[2] * 6.0 / rel[0]])
    frames = [rel + np.array([0.004, 0.001, -0.001])] if has_estimate else []
    queue = _inject(sensor, frames + [far])
    i = 0
    if has_estimate:
        assert _step_frame(sensor, 0, p)
        i = 1
    before_est = None if sensor.estimate is None else np.array(sensor.estimate, float, copy=True)
    before_rej = sensor.n_rejected
    changed = _step_frame(sensor, i, p)
    _require_consumed(queue)
    assert not changed
    assert sensor.n_rejected == before_rej + 1
    if before_est is None:
        assert sensor.estimate is None
    else:
        np.testing.assert_array_equal(np.asarray(sensor.estimate, float), before_est)


def test_W14_outlier_gate_and_recovery():
    """W14: sigma_d = 0.3 px, dx = 2 m. After 10 frames near the truth (the sensor's own noisy frames, seed 0, all
    accepted), a frame displaced 1 m laterally (+y) is rejected: n_rejected += 1 and the estimate is unchanged. Two
    more displaced frames make 3 consecutive rejections, which re-initialise the estimate to the latest frame
    (true drone position + that frame). Exact (definition); the re-initialised estimate is compared to 1e-12 m
    because Lambda^-1 eta reproduces the frame only up to round-off. The lateral sigma here is about 2 mm, so 1 m
    is far outside the 14.16 chi-square gate."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    opening = Opening(0.2, 1.3)
    sensor = StereoSensor(SensorSpec(8.0, sigma_d=0.3), opening, seed=0)
    p = np.array([WALL_X - 2.0, 0.0, 1.2])
    rel = opening.centre - p
    displaced = [rel + np.array([0.0, 1.0, 0.0]) + np.array([e, -e, e]) for e in (0.0, 0.003, -0.002)]
    queue = _inject(sensor, [None] * 10 + displaced)
    for i in range(10):
        _step_frame(sensor, i, p)
    _require_consumed(queue, upto=3)
    assert sensor.n_frames == 10 and sensor.n_rejected == 0, "the 10 genuine frames should all be accepted"
    good = np.array(sensor.estimate, float, copy=True)
    assert np.linalg.norm(good - opening.centre) < 0.05

    for j in range(2):
        changed = _step_frame(sensor, 10 + j, p)
        _require_consumed(queue, upto=2 - j)
        assert not changed, f"displaced frame {j + 1} changed the estimate"
        assert sensor.n_rejected == j + 1
        np.testing.assert_array_equal(np.asarray(sensor.estimate, float), good)

    assert _step_frame(sensor, 12, p), "the third consecutive displaced frame should re-initialise the filter"
    np.testing.assert_allclose(np.asarray(sensor.estimate, float), p + displaced[2], atol=1e-12, rtol=0)


@pytest.mark.parametrize("m", [(2.0, 0.3, -0.1), (5.5, -0.9, 0.45), (1.2, 0.0, 0.0)])
def test_W15_frame_covariance(m):
    """W15: the frame covariance Sigma_m equals sigma_d^2 J J^T with J a finite-difference Jacobian of the
    back-projection (x, y, z)(u, v, d) at the measured (u, v, d); 1e-6 relative (Frobenius norm), exact calculus.
    The implementation's Sigma_m is read as the filter covariance P after a single accepted frame (P = Lambda^-1 =
    Sigma_m, SPEC 9.10), with that frame injected through ``measure``. J: central differences, step 1e-6 times
    each coordinate's scale (truncation ~1e-12 relative, round-off ~1e-10)."""
    from drone.perception import Opening, SensorSpec, StereoSensor

    sigma_d = 0.3
    m = np.asarray(m, float)
    sensor = StereoSensor(SensorSpec(8.0, sigma_d=sigma_d), Opening(0.0, 1.2), seed=0)
    queue = _inject(sensor, [m])
    sensor.step(0, np.array([0.0, 0.0, 1.2]))
    _require_consumed(queue)
    assert sensor.estimate is not None, "the injected frame was not accepted"
    P = _covariance(sensor)

    uvd = _uvd_from_rel(m)
    J = np.zeros((3, 3))
    for j in range(3):
        h = 1e-6 * max(abs(uvd[j]), 1.0)
        e = np.zeros(3)
        e[j] = h
        J[:, j] = (_back_project(uvd + e) - _back_project(uvd - e)) / (2 * h)
    expected = sigma_d ** 2 * J @ J.T
    err = np.linalg.norm(P - expected) / np.linalg.norm(expected)
    assert err <= 1e-6, f"relative error {err:.3e}\nP =\n{P}\nexpected =\n{expected}"


def test_perfect_sensor_has_no_gating():
    """Supporting check of SPEC 9.10: with sigma_d = 0 there is no gating and the estimate is the latest frame,
    as in v1 (1e-12 m, W2's tolerance): a perfect sensor fed a frame 1 m off and then the true frame follows both,
    and n_rejected stays 0."""
    from drone.perception import Opening, StereoSensor, perfect

    opening = Opening(0.2, 1.3)
    sensor = StereoSensor(perfect(8.0), opening, seed=0)
    p = np.array([WALL_X - 2.0, 0.0, 1.2])
    rel = opening.centre - p
    off = rel + np.array([0.0, 1.0, 0.0])
    queue = _inject(sensor, [rel, off, rel])
    for i, expected in enumerate([rel, off, rel]):
        _step_frame(sensor, i, p)
        _require_consumed(queue, upto=2 - i)
        np.testing.assert_allclose(np.asarray(sensor.estimate, float), p + expected, atol=1e-12, rtol=0)
    assert sensor.n_rejected == 0


# --------------------------------------------------------------------------------------------------
# W7, W8: re-planner
# --------------------------------------------------------------------------------------------------

T1, T2 = 2.0, 9.0
EST1 = np.array([3.6, 0.3, 1.35])  # target offset (0.3, 0.15)
EST2 = np.array([3.6, -0.2, 1.05])  # target offset (-0.2, -0.15)


def _replanner():
    from drone.perception import ReplannedMission
    from drone.trajectory import course_mission

    base = course_mission()
    return ReplannedMission(course_mission()), base


def test_replanner_before_any_estimate_is_course_mission():
    """Supporting check of SPEC 9.4: before any estimate o = 0, so samples, phases and total time equal
    ``course_mission()`` exactly; no re-plan recorded."""
    mission, base = _replanner()
    assert mission.total_time == base.total_time
    assert mission.replan_times == [] and mission.deadline is None
    for t in np.arange(0.0, base.total_time + 1.0, 0.25):
        for a, b in zip(_pva(mission, t), _pva(base, t)):
            np.testing.assert_array_equal(a, b)
        assert mission.phase(t) == base.phase(t)


def test_W7_replan_continuity():
    """W7: at each re-plan time p, v and a just before and just after are equal within 1e-9 (full quintic boundary
    conditions). "Before" is ``sample(t)`` before ``update(t, ...)``, "after" is ``sample(t)`` after it. The first
    re-plan (t = 2 s) starts from o at rest; the second (t = 9 s, before the first deadline) starts with non-zero
    o_dot and o_ddot, which is checked so the test is not trivial. x is never changed (exact)."""
    mission, base = _replanner()

    before = _pva(mission, T1)
    assert mission.update(T1, EST1)
    after = _pva(mission, T1)
    for name, b, a in zip("pva", before, after):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, err_msg=f"{name} jumps at the first re-plan")
    t_d1 = mission.deadline
    assert t_d1 is not None and t_d1 > T2, f"first deadline {t_d1} should be after the second re-plan at {T2}"

    _, od, odd = _offset(mission, base, T2)
    assert np.linalg.norm(od[1:]) > 1e-3 and np.linalg.norm(odd[1:]) > 1e-3, (
        "offset rate/acceleration at the second re-plan should be non-zero", od, odd)
    before = _pva(mission, T2)
    assert mission.update(T2, EST2)
    after = _pva(mission, T2)
    for name, b, a in zip("pva", before, after):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, err_msg=f"{name} jumps at the second re-plan")
    assert mission.replan_times == [T1, T2]

    for t in np.arange(0.0, base.total_time + 1.0, 0.05):
        r, b = mission.sample(t), base.sample(t)
        assert (r.p[0], r.v[0], r.a[0]) == (b.p[0], b.v[0], b.a[0]), f"x motion changed at t = {t}"


@pytest.mark.parametrize("n_updates", [1, 2], ids=["one_replan", "replan_before_deadline"])
def test_W8_replan_reaches_target_and_holds(n_updates):
    """W8: at t_d (``deadline`` of the latest re-plan) o = target with zero o_dot and o_ddot, and afterwards it is
    held (checked at t_d + 0.3 s, at the end of the mission and 1 s past it); within 1e-9 (definition). The target is
    (y_hat, z_hat - 1.2)."""
    mission, base = _replanner()
    mission.update(T1, EST1)
    est = EST1
    if n_updates == 2:
        mission.update(T2, EST2)
        est = EST2
    target = np.array([est[1], est[2] - 1.2])
    np.testing.assert_allclose(np.asarray(mission.target, float), target, atol=1e-12, rtol=0)
    t_d = mission.deadline
    for t in (t_d, t_d + 0.3, base.total_time, base.total_time + 1.0):
        o, od, odd = _offset(mission, base, t)
        np.testing.assert_allclose(o[1:], target, atol=1e-9, rtol=0, err_msg=f"offset at t = {t}")
        np.testing.assert_allclose(od[1:], 0.0, atol=1e-9, err_msg=f"offset rate at t = {t}")
        np.testing.assert_allclose(odd[1:], 0.0, atol=1e-9, err_msg=f"offset acceleration at t = {t}")
    # The final hover is at (5, y_hat, z_hat) (SPEC 9.4).
    np.testing.assert_allclose(mission.sample(base.total_time + 1.0).p, [5.0, est[1], est[2]], atol=1e-9, rtol=0)


A_MAX = 5.0  # SPEC 9.10
T_A_FACTOR = 5.7735  # SPEC 9.10: 10 / sqrt(3)


def _t_a(delta_o):
    """SPEC 9.10: T_a = sqrt(5.7735 |delta_o| / a_max)."""
    return float(np.sqrt(T_A_FACTOR * np.linalg.norm(delta_o) / A_MAX))


def test_replanner_deadline_rule():
    """Supporting check of SPEC 9.4 / 9.9 / 9.10 (v2): the re-plan duration is T = max(t_d - t, 0.15 s, T_a) and
    ``deadline`` = t + T, with t_d the time the nominal x reaches x_hat - 0.35 m. Three cases, one per binding term:
    t_d (EST1 at t = 2 s, x reaches 3.25 m during ``through``), T_a (EST1 at t = 13.5 s, x already past 3.25 m,
    T_a = 0.62 s) and 0.15 s (a 1 cm offset at t = 13.5 s, T_a = 0.11 s). Tolerance 1e-6 s (SPEC 9.9: t_d is found
    to better than 1e-6 s). Updated for v2: the late case expected t + 0.15 s under v1."""
    mission, base = _replanner()
    mission.update(T1, EST1)
    expected = _time_nominal_x_reaches(base, EST1[0] - MARGIN)
    assert expected - T1 > max(0.15, _t_a([EST1[1], EST1[2] - 1.2]))  # t_d binds
    assert abs(mission.deadline - expected) <= 1e-6, (mission.deadline, expected)

    t_late = 13.5  # x is already past 3.25 m here
    assert float(base.sample(t_late).p[0]) > EST1[0] - MARGIN
    late, _ = _replanner()
    late.update(t_late, EST1)
    T_a = _t_a([EST1[1], EST1[2] - 1.2])
    assert T_a > 0.15
    assert abs(late.deadline - (t_late + T_a)) <= 1e-6, (late.deadline, t_late + T_a)

    small, _ = _replanner()
    est_small = np.array([3.6, 0.01, 1.2])
    assert _t_a([0.01, 0.0]) < 0.15
    small.update(t_late, est_small)
    assert abs(small.deadline - (t_late + 0.15)) <= 1e-6, small.deadline


def test_replanner_ignores_small_change():
    """Supporting check of SPEC 9.10 (v2; replaces the v1 sub-millimetre test): an estimate that moved by 1 cm or
    less since the latest re-plan does not re-plan (``update`` returns False, nothing recorded, samples unchanged);
    0.5 mm and 9 mm are tried. A 2 cm move re-plans. All updates are 1 s after the first re-plan and far from its
    deadline (about 11.4 s), so only the size rule decides."""
    mission, _ = _replanner()
    assert mission.update(T1, EST1)
    deadline, target = mission.deadline, np.asarray(mission.target, float).copy()
    ref = _pva(mission, 5.0)
    for dy in (0.0005, 0.009):
        assert not mission.update(3.0, EST1 + np.array([0.0, dy, 0.0])), dy
        assert mission.replan_times == [T1] and mission.deadline == deadline
        np.testing.assert_array_equal(np.asarray(mission.target, float), target)
        for a, b in zip(_pva(mission, 5.0), ref):
            np.testing.assert_array_equal(a, b)
    assert mission.update(3.0, EST1 + np.array([0.0, 0.02, 0.0]))
    assert mission.replan_times == [T1, 3.0]


def test_replanner_target_clamp():
    """Supporting check of SPEC 9.10: the target offset is clamped to |o_y| <= 1.0 m and |o_z| <= 0.6 m (exact,
    definition), on both sides; an in-range target is not changed."""
    for est, expected in [((3.6, 1.5, 2.2), (1.0, 0.6)), ((3.6, -1.7, 0.2), (-1.0, -0.6)),
                          ((3.6, 0.9, 1.7), (0.9, 0.5))]:
        mission, _ = _replanner()
        assert mission.update(T1, np.array(est))
        np.testing.assert_allclose(np.asarray(mission.target, float), expected, atol=1e-12, rtol=0,
                                   err_msg=f"estimate {est}")


# --------------------------------------------------------------------------------------------------
# W16, W17: re-planner v2 (feasibility, commit and rate limit)
# --------------------------------------------------------------------------------------------------

def test_W16_feasible_acceleration():
    """W16: a single re-plan from rest whose acceleration bound is binding has max |o_ddot| <= a_max + 1e-6 =
    5 m/s^2 + 1e-6 over its duration, sampled every 1 ms (definition of T_a). The re-plan is at t = 13.5 s, when
    the nominal x is already past x_hat - 0.35, so t_d - t is in the past; the estimate (3.6, 0.8, 1.6) gives
    delta_o = (0.8, 0.4), T_a = 1.02 s > 0.15 s, so T_a binds (checked through ``deadline``, 1e-6 s). |o_ddot| is
    the norm of (o_ddot_y, o_ddot_z), which is at least each component."""
    mission, base = _replanner()
    t0 = 13.5
    est = np.array([3.6, 0.8, 1.6])
    T_a = _t_a([0.8, 0.4])
    assert T_a > 0.15 and float(base.sample(t0).p[0]) > est[0] - MARGIN
    o, od, odd = _offset(mission, base, t0)
    assert not np.any(o) and not np.any(od) and not np.any(odd)  # from rest
    assert mission.update(t0, est)
    assert abs(mission.deadline - (t0 + T_a)) <= 1e-6, (mission.deadline, t0 + T_a)
    peak = 0.0
    for t in np.arange(t0, mission.deadline + 1e-12, 0.001):
        peak = max(peak, float(np.linalg.norm(_offset(mission, base, t)[2][1:])))
    assert peak <= A_MAX + 1e-6, f"peak offset acceleration {peak:.9f} m/s^2"
    assert peak > 0.99 * A_MAX  # the bound really binds (sampling at 1 ms reaches the peak closely)


def test_W17_first_update_always_replans():
    """W17 (first part): the first update always re-plans, even when the estimate is the nominal centre (zero
    change) or arrives late (t = 13.5 s); exact (definition)."""
    for t, est in [(T1, np.array([3.6, 0.0, 1.2])), (13.5, EST1), (0.0, EST1)]:
        mission, _ = _replanner()
        assert mission.update(t, est), (t, est)
        assert mission.replan_times == [t]


@pytest.mark.parametrize("case", ["near_deadline", "too_soon", "small_change"])
def test_W17_commit_and_rate_limit(case):
    """W17: after a first re-plan at t = 2 s (EST1, deadline about 11.4 s), an update returns False (exact,
    definition) when
    - near_deadline: < 0.3 s remain before the deadline (update at deadline - 0.2 s, 5 cm move);
    - too_soon: < 0.1 s after the latest re-plan (update at t = 2.05 s, 5 cm move);
    - small_change: the estimate moved <= 1 cm (9 mm, at t = 3 s).
    The plan, target and deadline are unchanged. A positive control (5 cm at t = 3 s) re-plans, so each False is
    due to the one rule broken."""
    move = np.array([0.0, 0.05, 0.0])
    mission, _ = _replanner()
    assert mission.update(T1, EST1)
    d1 = mission.deadline
    assert d1 - T1 > 1.0
    t, est = {
        "near_deadline": (d1 - 0.2, EST1 + move),
        "too_soon": (T1 + 0.05, EST1 + move),
        "small_change": (3.0, EST1 + np.array([0.0, 0.009, 0.0])),
    }[case]
    target = np.asarray(mission.target, float).copy()
    ref = _pva(mission, d1 - 0.1)
    assert not mission.update(t, est)
    assert mission.replan_times == [T1] and mission.deadline == d1
    np.testing.assert_array_equal(np.asarray(mission.target, float), target)
    for a, b in zip(_pva(mission, d1 - 0.1), ref):
        np.testing.assert_array_equal(a, b)

    control, _ = _replanner()
    control.update(T1, EST1)
    assert control.update(3.0, EST1 + move), "positive control: a 5 cm move at t = 3 s must re-plan"


# --------------------------------------------------------------------------------------------------
# W9: blind equals stage 1
# --------------------------------------------------------------------------------------------------

def test_W9_blind_equals_stage1():
    """W9: blind (perfect(0)) on the course: the reference equals ``course_mission()`` at every step, and with the
    opening at (0, 1.2) the whole log equals a stage-1 run (no ``perception``); exact (nothing seen, nothing
    changes). Also blind with a randomly drawn opening (seed 7): the reference is still exactly the stage-1
    reference."""
    from drone.perception import Opening, perfect, sample_opening
    from drone.sim import run
    from drone.trajectory import course_mission

    params = _params()
    stage1 = run(_geometric(params), course_mission(), model=_course_model())
    blind = run(_geometric(params), course_mission(), model=_course_model(),
                perception=(perfect(0.0), Opening(0.0, 1.2)))
    _assert_log_contains(stage1, blind)

    base = course_mission()
    expected_ref = np.array([np.asarray(base.sample(float(t)).p, float) for t in blind.t])
    np.testing.assert_array_equal(np.asarray(blind.p_ref, float), expected_ref)

    blind_random = run(_geometric(params), course_mission(), model=_course_model(),
                       perception=(perfect(0.0), sample_opening(7)), seed=7)
    np.testing.assert_array_equal(np.asarray(blind_random.p_ref, float), np.asarray(stage1.p_ref, float))


# --------------------------------------------------------------------------------------------------
# W10: seeded
# --------------------------------------------------------------------------------------------------

def test_W10_same_seed_identical_run():
    """W10 (first half): the same seed gives an identical run (exact): two clear-weather course runs (3 s) with seed
    5 and opening ``sample_opening(5)`` produce identical logs."""
    from drone.perception import WEATHER, sample_opening
    from drone.sim import run
    from drone.trajectory import course_mission

    params = _params()
    logs = [run(_geometric(params), course_mission(), model=_course_model(), duration=3.0, seed=5,
                perception=(WEATHER["clear"], sample_opening(5))) for _ in range(2)]
    _assert_logs_identical(*logs)


def test_W10_different_seeds_move_the_opening():
    """W10 (second half): different seeds move the opening (not equal): seeds 0-19 give 20 distinct openings, each
    inside the 9.1 ranges. Supporting: the draw is ``default_rng(seed)``, y first then z (SPEC 9.8), checked to
    1e-12 m (a test choice; uniform(a, b) vs a + (b - a) U differ only by round-off). Two sensors with the same
    opening but different seeds give different noisy estimates (noise seeded from the run seed)."""
    from drone.perception import Opening, SensorSpec, StereoSensor, sample_opening

    openings = [sample_opening(i) for i in range(20)]
    assert len({(o.y, o.z) for o in openings}) == 20
    for i, o in enumerate(openings):
        assert -0.5 <= o.y <= 0.5 and 1.0 <= o.z <= 1.4, (i, o)
        rng = np.random.default_rng(i)
        y = rng.uniform(-0.5, 0.5)
        z = 1.2 + rng.uniform(-0.2, 0.2)
        assert abs(o.y - y) <= 1e-12 and abs(o.z - z) <= 1e-12, (i, o, y, z)
    assert sample_opening(3) == sample_opening(3)

    spec = SensorSpec(8.0, sigma_d=0.3)
    est = []
    for seed in (1, 2):
        s = StereoSensor(spec, Opening(0.1, 1.25), seed=seed)
        s.step(0, np.array([0.0, 0.0, 1.2]))
        est.append(np.asarray(s.estimate, float))
    assert not np.array_equal(est[0], est[1])


# --------------------------------------------------------------------------------------------------
# W11: feasibility with full preview
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [_geometric, _lqr], ids=["geometric", "lqr"])
def test_W11_full_preview_is_feasible(make):
    """W11: perfect(8), opening drawn per seed (seeds 0-19), geometric and LQR succeed on 20/20 seeds. Why: with the
    opening seen from the start the task must be easy, or the experiment measures the planner, not preview."""
    from drone.perception import perfect
    from drone.sweep import run_preview_sweep

    rows = run_preview_sweep(make, {"perfect(8)": perfect(8.0)}, 20, processes=1)
    assert len(rows) == 20
    assert sorted(r["seed"] for r in rows) == list(range(20))
    failed = [(r["seed"], r["y_o"], r["z_o"], r.get("max_error"), r.get("wall_contacts")) for r in rows
              if not r["success"]]
    assert not failed, f"failed seeds (seed, y_o, z_o, max_error, wall_contacts): {failed}"


# --------------------------------------------------------------------------------------------------
# W12: more preview must not hurt
# --------------------------------------------------------------------------------------------------

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")


def _row_distance(row):
    """Preview distance D of a row: a ``D`` key if present, else the last number in its ``label``."""
    if "D" in row:
        return float(row["D"])
    nums = _NUM.findall(str(row.get("label", "")))
    if not nums:
        pytest.fail(f"cannot read the preview distance from row label {row.get('label')!r} in {PREVIEW_JSON}")
    return float(nums[-1])


def _load_preview_rows():
    """{controller: [rows]} from ``results/preview.json``.

    Accepted formats (SPEC 9.5/9.8 do not fix the file layout): ``{controller: [rows]}``; ``{"runs" | "rows" |
    "results": ...}`` wrapping either form; or a list of rows that each carry a ``controller`` key. Rows are
    ``run_preview_sweep`` dicts (``label``, ``seed``, ``success``, ...).
    """
    if not PREVIEW_JSON.is_file():
        pytest.fail(f"{PREVIEW_JSON} does not exist: run `python run_preview.py --experiment preview` first "
                    "(SPEC 9.5). W12 fails rather than skips without it.")
    data = json.loads(PREVIEW_JSON.read_text())
    for key in ("runs", "rows", "results"):
        if isinstance(data, dict) and key in data and isinstance(data[key], (list, dict)):
            data = data[key]
            break
    if isinstance(data, list):
        out = {}
        for r in data:
            if "controller" not in r:
                pytest.fail(f"{PREVIEW_JSON}: list rows need a 'controller' key; got keys {sorted(r)}")
            out.setdefault(r["controller"], []).append(r)
        return out
    if isinstance(data, dict) and data and all(isinstance(v, list) for v in data.values()):
        return data
    pytest.fail(f"{PREVIEW_JSON}: unrecognised layout (top-level keys {list(data)[:10]})")


def test_W12_more_preview_does_not_hurt():
    """W12: E1 success at D = 8 is at least E1 success at D = 0, for every controller in ``results/preview.json``
    (comparison >=). Why: more preview must not hurt on average; a violation is investigated, not hidden. Also
    checks the file covers the six controllers of SPEC 9.5 with 20 runs at each of D = 0 and D = 8."""
    data = _load_preview_rows()
    assert len(data) == 6, f"expected six controllers (SPEC 9.5), found {sorted(data)}"
    report, bad = [], []
    for ctrl, rows in data.items():
        at = {D: [r for r in rows if _row_distance(r) == D] for D in (0.0, 8.0)}
        for D, rs in at.items():
            assert len(rs) == 20, f"{ctrl}: {len(rs)} runs at D = {D} (SPEC 9.5: 20)"
        s0 = sum(bool(r["success"]) for r in at[0.0]) / len(at[0.0])
        s8 = sum(bool(r["success"]) for r in at[8.0]) / len(at[8.0])
        report.append(f"{ctrl}: D=0 {s0:.2f}, D=8 {s8:.2f}")
        if s8 < s0:
            bad.append(ctrl)
    assert not bad, f"success at D = 8 below D = 0 for {bad}: " + "; ".join(report)


# --------------------------------------------------------------------------------------------------
# W18: stability of the shared reference under weather (v2)
# --------------------------------------------------------------------------------------------------

CLAMP_Y, CLAMP_Z = 1.0, 0.6  # SPEC 9.10


@pytest.mark.parametrize("level", ["clear", "rain", "fog", "dense_fog", "smoke", "night_lit"])
def test_W18_reference_stays_bounded(level):
    """W18: every E2 level, 20 seeds (seed i, opening ``sample_opening(i)``), geometric controller, full course:
    the reference offset o = p_ref - course_mission().sample(t).p (y, z) stays within the clamp |o_y| <= 1.0 m,
    |o_z| <= 0.6 m, and the reference acceleration offset stays within 3 a_max = 15 m/s^2 (as stated; why: v1
    reached 15 m, v2's feasibility, commit and clamp must keep it bounded).

    Route (no public accessor for the reference acceleration of a run): o_ddot is the second difference of the
    logged offset at the 2 ms step, (o[i+1] - 2 o[i] + o[i-1]) / dt^2, with |o_ddot| the (y, z) norm. Its error is
    at most about jerk * dt; with a_max-limited re-plans of at least 0.15 s the jerk stays below ~400 m/s^3, i.e.
    < 1 m/s^2 of the 15 m/s^2 bound. The offset bound gets a 1e-12 m round-off allowance (ROUND: an offset held
    exactly at the clamp is recovered by subtracting two ~1 m numbers)."""
    from drone.perception import WEATHER, sample_opening
    from drone.sim import run
    from drone.trajectory import course_mission

    params = _params()
    base = course_mission()
    spec = WEATHER[level]
    bad = []
    for seed in range(20):
        log = run(_geometric(params), course_mission(), model=_course_model(), seed=seed,
                  perception=(spec, sample_opening(seed)))
        t = np.asarray(log.t, float)
        np.testing.assert_allclose(np.diff(t), DT, atol=1e-9, err_msg="log not sampled every simulation step")
        o = np.asarray(log.p_ref, float)[:, 1:] - np.array([np.asarray(base.sample(float(ti)).p, float)[1:]
                                                             for ti in t])
        oddot = (o[2:] - 2.0 * o[1:-1] + o[:-2]) / DT ** 2
        max_y, max_z = float(np.max(np.abs(o[:, 0]))), float(np.max(np.abs(o[:, 1])))
        max_a = float(np.max(np.linalg.norm(oddot, axis=1)))
        if max_y > CLAMP_Y + 1e-12 or max_z > CLAMP_Z + 1e-12 or max_a > 3 * A_MAX:
            bad.append((seed, round(max_y, 4), round(max_z, 4), round(max_a, 3)))
    assert not bad, f"{level}: (seed, max|o_y|, max|o_z|, max|o_ddot|) outside the W18 bounds: {bad}"
