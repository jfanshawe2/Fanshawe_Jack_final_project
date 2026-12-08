"""Stage 6 (course B: three hidden openings at speed): oracles C1-C8 of SPEC.md section 10.5.

Written from SPEC.md alone (sections 1, 2, 5, 9 and 10; interfaces of 9.8 and 10.7) and
``assets/scene_course.xml`` (``assets/scene_course_b.xml`` did not exist when this file was written, so the
course B geometry is taken from 10.1/10.7). Nothing under ``drone/`` and no top-level script was read. Every
``drone`` import is inside a test so collection works before the modules exist.

Test choices not fixed by the SPEC (each documented where it is used):
- ``MultiStereoSensor``, ``MultiWallReplanner``, ``place_openings`` and ``sample_openings`` are imported from
  ``drone.perception`` (10.7 places ``Opening`` and ``sample_openings`` there and lists the others with them).
- C1: the fresh ``course_b`` model gives the "unchanged" reference values (x position, x half-thickness). A box's
  bounding radius is ``norm(geom_size)`` (SPEC 9.9). Collisions are probed by placing the drone with
  ``drone.state.set_state`` (which calls ``mj_forward``, so ``data.contact`` is filled) and looking for a contact
  between a drone geom and the named wall geom. Overlapping poses put the drone 5 cm inside a side box's inner face,
  or 3 cm across a top/bottom box's face (the drone's collision geoms span about 10 cm in z, so the pose overlaps
  whether ``p`` is read as the centre of mass or the body origin). The "old position" check puts the drone at the
  new opening centre, which overlapped an old box (verified on a fresh model as a premise): no wall contact there.
- C2: the take-off (t < 4 s) is only checked at its phase junctions (10.7 defines the flight part, not the climb
  profile). Grid continuity on t >= 4 s uses the designed bounds max|a| = 1.875 V / T_r and max|jerk| =
  5.7735 V / T_r^2 (both from 10.7's blend s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5).
- C3: one blind ``drone.sim.run`` (default ``GeometricController``, ``course_b`` scene, V = 3.5) and the
  ``MultiWallReplanner`` driven directly with no estimates, for every V.
- C4: the sensor and planner are driven by hand with the drone on the nominal reference, in the order of 10.7
  (``sensor.step``, then ``tick``, then ``update`` per changed wall), V = 3.5.
- C6: clear weather, V = 3.5, a 6 s run (the ramp starts at 4 s; wall 1 is in range from the start).
- C7: as W18: the reference acceleration offset is the 2 ms second difference of the logged offset.
- C8: reads ``results/course_b_speed.json`` ({controller: [rows]} with ``label``, ``V``, ``success``); a missing
  file fails, never skips.
"""

import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

from conftest import DT, REPO_ROOT, drone_body_id

SPEED_JSON = Path(REPO_ROOT) / "results" / "course_b_speed.json"

WALLS = (4.0, 8.0, 12.0)  # SPEC 10.1
HALF = 0.4  # SPEC 9.1 / 10.1: opening half-size
WALL_TOP = 2.4  # SPEC 10.1: wall height
NOMINAL_Z = 1.2  # SPEC 9.1
MARGIN = 0.35  # SPEC 10.2: wall switch at wall_x + 0.35
SPEEDS = (1.5, 2.5, 3.5, 4.5)  # SPEC 10.1
A_MAX = 5.0  # SPEC 9.10
CLAMP_Y, CLAMP_Z = 1.0, 0.6  # SPEC 9.10
PARTS = ("bottom", "top", "left", "right")
WEATHER_LEVELS = ("clear", "rain", "fog", "dense_fog", "smoke", "night_lit")  # SPEC 9.3 / 10.4 E4


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def _course_b_model():
    from drone.model import build_model

    return build_model("course_b")


def _params():
    from drone.model import build_model, params_from_model

    return params_from_model(build_model(scene="empty"))


def _geometric(params, mission=None, seed=0):
    from drone.controllers.geometric import GeometricController

    return GeometricController(params)


def _lqr(params, mission=None, seed=0):
    from drone.controllers.lqr import LQRController

    return LQRController(params, Q=None, R=None)


def _gname(i, part):
    """Geom name of wall i (1-based) part, SPEC 10.1."""
    return f"wall{i}_{part}"


def _geom(model, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"geom {name} not found in the course_b model"
    return gid


def _box(model, name):
    g = _geom(model, name)
    return model.geom_pos[g].copy(), model.geom_size[g].copy(), float(model.geom_rbound[g])


def _ramp_time(V):
    """SPEC 10.7: T_r = min(2, 4 / V)."""
    return min(2.0, 4.0 / V)


def _cruise_window(V):
    """(start, end) of the cruise section, SPEC 10.7: ramp-up from t = 4 s for T_r, cruise of 15 - V T_r metres."""
    T_r = _ramp_time(V)
    t0 = 4.0 + T_r
    return t0, t0 + (15.0 - V * T_r) / V


def _pva(mission, t):
    r = mission.sample(t)
    return np.asarray(r.p, float).copy(), np.asarray(r.v, float).copy(), np.asarray(r.a, float).copy()


def _log_fields(log):
    if is_dataclass(log):
        return {f.name: getattr(log, f.name) for f in fields(log)}
    return dict(vars(log))


def _assert_logs_identical(a, b):
    fa, fb = _log_fields(a), _log_fields(b)
    assert fa.keys() == fb.keys()
    for k, v in fa.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(fb[k], v, err_msg=f"Log.{k} differs")
        else:
            assert fb[k] == v, f"Log.{k} differs"


def _drone_geoms(model):
    root = drone_body_id(model)
    return {g for g in range(model.ngeom) if int(model.body_rootid[model.geom_bodyid[g]]) == root}


def _wall_contacts_at(model, p):
    """Names of the wall geoms in contact with the drone placed (at rest, level) at p."""
    from drone.state import set_state

    data = mujoco.MjData(model)
    set_state(model, data, np.asarray(p, float))
    mujoco.mj_forward(model, data)  # harmless if set_state already did it (SPEC 2)
    drone = _drone_geoms(model)
    hit = set()
    for c in data.contact[: data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        for a, b in ((g1, g2), (g2, g1)):
            if a in drone and b not in drone:
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, b) or ""
                if name.startswith("wall"):
                    hit.add(name)
    return hit


# Openings for C1, chosen so the drone at each new opening centre overlapped an old (nominal) box:
# wall 1 moves +0.5 m (old left box), wall 2 moves -0.5 m and up (old right box), wall 3 moves +0.15 m and down
# (old left box: the drone's 0.31 m half-span reaches y = 0.46 > 0.4).
C1_OPENINGS = ((0.5, 1.2), (-0.5, 1.35), (0.15, 1.0))


def _make_openings(yz):
    from drone.perception import Opening

    return tuple(Opening(y, z, x=wx) for (y, z), wx in zip(yz, WALLS))


# --------------------------------------------------------------------------------------------------
# C1: place_openings geometry and live collisions
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["hand", "seed3"])
def test_C1_place_openings_geometry(source):
    """C1 (geometry): ``place_openings`` on course B puts every wall's faces at y_i +/- 0.4 and z_i +/- 0.4, keeps
    the x positions 4, 8, 12 and the 0.06 m half-thickness, the left/right boxes shift by y_i and sit at z_i, the
    top/bottom boxes are centred at y_i, the bottom box starts at z = 0, the top box ends at z = 2.4, and every
    bounding radius equals |size|. Tolerance 1e-12 m: exact geometry (SPEC 10.5). Two opening sets: hand-chosen and
    ``sample_openings(3)``."""
    from drone.perception import place_openings, sample_openings

    tol = 1e-12
    openings = _make_openings(C1_OPENINGS) if source == "hand" else sample_openings(3)
    assert len(openings) == 3
    fresh = _course_b_model()
    model = _course_b_model()
    place_openings(model, openings)

    for i, (op, wx) in enumerate(zip(openings, WALLS), start=1):
        y, z = float(op.y), float(op.z)
        new = {p: _box(model, _gname(i, p)) for p in PARTS}
        old = {p: _box(fresh, _gname(i, p)) for p in PARTS}
        for p in PARTS:
            (p0, s0, _), (p1, s1, rb) = old[p], new[p]
            assert abs(p1[0] - wx) <= tol, f"wall{i}_{p}: x = {p1[0]}, expected {wx}"
            assert abs(p0[0] - wx) <= tol, f"fresh wall{i}_{p}: x = {p0[0]}, expected {wx}"
            assert abs(s1[0] - s0[0]) <= tol and abs(s1[0] - 0.06) <= tol, f"wall{i}_{p}: thickness changed"
            assert abs(rb - float(np.linalg.norm(s1))) <= tol, f"wall{i}_{p}: rbound {rb} != |size|"
        (pl, sl, _), (pr, sr, _) = new["left"], new["right"]
        (pb, sb, _), (pt, st, _) = new["bottom"], new["top"]
        assert abs((pl[1] - sl[1]) - (y + HALF)) <= tol, f"wall{i}: left inner face not at y + 0.4"
        assert abs((pr[1] + sr[1]) - (y - HALF)) <= tol, f"wall{i}: right inner face not at y - 0.4"
        assert abs((pb[2] + sb[2]) - (z - HALF)) <= tol, f"wall{i}: bottom top face not at z - 0.4"
        assert abs((pt[2] - st[2]) - (z + HALF)) <= tol, f"wall{i}: top bottom face not at z + 0.4"
        assert abs(pb[2] - sb[2]) <= tol, f"wall{i}: bottom box does not start at z = 0"
        assert abs((pt[2] + st[2]) - WALL_TOP) <= tol, f"wall{i}: top box does not end at z = 2.4"
        assert abs(pb[1] - y) <= tol and abs(pt[1] - y) <= tol, f"wall{i}: top/bottom not centred at y"
        assert abs(pl[2] - z) <= tol and abs(pr[2] - z) <= tol, f"wall{i}: left/right not at height z"
        assert abs(pl[1] - (old["left"][0][1] + y)) <= tol, f"wall{i}: left box not shifted by y"
        assert abs(pr[1] - (old["right"][0][1] + y)) <= tol, f"wall{i}: right box not shifted by y"


def test_C1_collisions_live_at_moved_boxes():
    """C1 (BVH refit, exact): after ``place_openings``, a drone pose overlapping each moved box (12 boxes) is in
    contact with that box, and the drone at each new opening centre, which overlapped an old box, touches no wall.
    Premise checked on a fresh model: the opening-centre poses do touch the old wall there, so the second check is
    not vacuous. Why: SPEC 10.5 / DEV_LOG F11 (stale collision tree)."""
    from drone.perception import place_openings

    openings = _make_openings(C1_OPENINGS)
    fresh = _course_b_model()
    for i, (y, z) in enumerate(C1_OPENINGS, start=1):
        hit = _wall_contacts_at(fresh, (WALLS[i - 1], y, z))
        assert any(n.startswith(f"wall{i}_") for n in hit), (
            f"test premise: the drone at ({WALLS[i - 1]}, {y}, {z}) should overlap the unmoved wall {i}; got {hit}")

    model = _course_b_model()
    place_openings(model, openings)
    missed, stale = [], []
    for i, ((y, z), wx) in enumerate(zip(C1_OPENINGS, WALLS), start=1):
        poses = {
            "left": (wx, y + HALF + 0.05, z),
            "right": (wx, y - HALF - 0.05, z),
            "bottom": (wx, y, z - HALF - 0.03),
            "top": (wx, y, z + HALF + 0.03),
        }
        for part, p in poses.items():
            if _gname(i, part) not in _wall_contacts_at(model, p):
                missed.append((_gname(i, part), p))
        hit = _wall_contacts_at(model, (wx, y, z))
        if hit:
            stale.append(((wx, y, z), sorted(hit)))
    assert not missed, f"no contact with the moved box at an overlapping pose: {missed}"
    assert not stale, f"contacts at the new opening centre (old box still colliding?): {stale}"


# --------------------------------------------------------------------------------------------------
# C2: base reference
# --------------------------------------------------------------------------------------------------

def _s(tau):
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def _s_int(tau):
    return 2.5 * tau ** 4 - 3 * tau ** 5 + tau ** 6


@pytest.mark.parametrize("V", SPEEDS)
def test_C2_cruise_speed_and_distance(V):
    """C2: between the ramps the speed (|v|, with v = (V, 0, 0)) equals V at every 1 ms sample, the flight covers
    15 m in x (x = 0 at t = 4 s, 15 m at the end and during the 2 s hold at (15, 0, 1.2)), y = 0, z = 1.2 throughout
    the flight, and every wall lies in the cruise section. Tolerance 1e-9: exact construction (SPEC 10.5). Also the
    attributes ``V`` and ``wall_x`` and the total time 4 + 2 T_r + (15 - V T_r) / V + 2 (SPEC 10.1/10.7)."""
    from drone.trajectory import course_b_mission

    tol = 1e-9
    m = course_b_mission(V)
    assert m.V == V
    assert tuple(m.wall_x) == WALLS
    T_r = _ramp_time(V)
    tc0, tc1 = _cruise_window(V)
    assert abs(m.total_time - (tc1 + T_r + 2.0)) <= tol, (m.total_time, tc1 + T_r + 2.0)

    for t in np.linspace(tc0, tc1, int(round((tc1 - tc0) / 0.001)) + 1):
        p, v, a = _pva(m, float(t))
        assert abs(np.linalg.norm(v) - V) <= tol, f"V={V}: speed {np.linalg.norm(v)} at t={t}"
        np.testing.assert_allclose(v, [V, 0.0, 0.0], atol=tol, rtol=0, err_msg=f"V={V}: v at t={t}")
        np.testing.assert_allclose(p[1:], [0.0, NOMINAL_Z], atol=tol, rtol=0, err_msg=f"V={V}: y, z at t={t}")

    x_c0, x_c1 = float(m.sample(tc0).p[0]), float(m.sample(tc1).p[0])
    assert abs(x_c0 - V * T_r / 2) <= tol and abs(x_c1 - (15.0 - V * T_r / 2)) <= tol, (x_c0, x_c1)
    assert x_c0 <= WALLS[0] and x_c1 >= WALLS[-1], f"V={V}: walls not inside the cruise [{x_c0}, {x_c1}]"

    np.testing.assert_allclose(m.sample(4.0).p, [0.0, 0.0, NOMINAL_Z], atol=tol, rtol=0)
    for t in (tc1 + T_r, tc1 + T_r + 1.0, m.total_time, m.total_time + 1.0):
        p, v, a = _pva(m, t)
        np.testing.assert_allclose(p, [15.0, 0.0, NOMINAL_Z], atol=tol, rtol=0, err_msg=f"V={V}: hold p at t={t}")
        np.testing.assert_allclose(v, 0.0, atol=tol, err_msg=f"V={V}: hold v at t={t}")
        np.testing.assert_allclose(a, 0.0, atol=tol, err_msg=f"V={V}: hold a at t={t}")
    assert float(m.sample(m.total_time).p[0]) - float(m.sample(4.0).p[0]) == pytest.approx(15.0, abs=tol)


@pytest.mark.parametrize("V", SPEEDS)
def test_C2_ramps_as_designed(V):
    """C2: the ramp-up has velocity V s(tau), tau = (t - 4) / T_r, with s = 10 tau^3 - 15 tau^4 + 6 tau^5, position
    V T_r (2.5 tau^4 - 3 tau^5 + tau^6), and acceleration (V / T_r) s'(tau); the ramp-down mirrors it. Peak ramp
    acceleration = (V / T_r) s'(1/2) = 1.875 V / T_r (and -1.875 V / T_r on the ramp-down), with no 1 ms sample
    above it. T_r = min(2, 4 / V). Tolerance 1e-9: exact construction (SPEC 10.5/10.7)."""
    from drone.trajectory import course_b_mission

    tol = 1e-9
    m = course_b_mission(V)
    T_r = _ramp_time(V)
    tc0, tc1 = _cruise_window(V)
    peak = 1.875 * V / T_r
    for tau in np.linspace(0.0, 1.0, 41):
        t_up, t_down = 4.0 + tau * T_r, tc1 + tau * T_r
        p, v, a = _pva(m, float(t_up))
        sd = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
        assert abs(v[0] - V * _s(tau)) <= tol, (V, tau, v)
        assert abs(p[0] - V * T_r * _s_int(tau)) <= tol, (V, tau, p)
        assert abs(a[0] - V / T_r * sd) <= tol, (V, tau, a)
        # Mirror: speed on the ramp-down at tau equals the ramp-up speed at 1 - tau.
        p2, v2, a2 = _pva(m, float(t_down))
        assert abs(v2[0] - V * _s(1.0 - tau)) <= tol, (V, tau, v2)
        assert abs(a2[0] + V / T_r * sd) <= tol, (V, tau, a2)
        assert abs(p2[0] - (15.0 - V * T_r * _s_int(1.0 - tau))) <= tol, (V, tau, p2)

    assert abs(float(m.sample(4.0 + T_r / 2).a[0]) - peak) <= tol
    assert abs(float(m.sample(tc1 + T_r / 2).a[0]) + peak) <= tol
    ax = np.array([float(m.sample(float(t)).a[0]) for t in np.arange(4.0, tc1 + T_r + 1e-12, 0.001)])
    assert ax.max() <= peak + tol and ax.min() >= -peak - tol, (ax.max(), ax.min(), peak)


@pytest.mark.parametrize("V", SPEEDS)
def test_C2_continuity(V):
    """C2: speed and acceleration continuous. (a) At every phase junction (t = 1, 3, 4, ramp-up end, cruise end,
    ramp-down end), v and a just before and after (t -/+ 1e-12 s) agree within 1e-9 (a continuous v or a moves by at
    most 2e-12 times the next derivative there). (b) On a 1 ms grid over the flight, consecutive samples differ by at
    most h max|a| (v) and h max|jerk| (a), plus 1e-9, with the designed bounds 1.875 V / T_r and 5.7735 V / T_r^2. A
    jump anywhere would break (b). Tolerance 1e-9: exact construction (SPEC 10.5)."""
    from drone.trajectory import course_b_mission

    tol = 1e-9
    m = course_b_mission(V)
    T_r = _ramp_time(V)
    tc0, tc1 = _cruise_window(V)
    eps = 1e-12
    for tj in (1.0, 3.0, 4.0, tc0, tc1, tc1 + T_r):
        _, v0, a0 = _pva(m, tj - eps)
        _, v1, a1 = _pva(m, tj + eps)
        np.testing.assert_allclose(v1, v0, atol=tol, rtol=0, err_msg=f"V={V}: v jumps at t={tj}")
        np.testing.assert_allclose(a1, a0, atol=tol, rtol=0, err_msg=f"V={V}: a jumps at t={tj}")

    h = 0.001
    a_max = 1.875 * V / T_r
    j_max = 5.7735 * V / T_r ** 2 * (1 + 1e-4)  # 10 / sqrt(3), rounded down at the 5th digit
    ts = np.arange(4.0, m.total_time + 0.5, h)
    vs = np.array([_pva(m, float(t))[1] for t in ts])
    acc = np.array([_pva(m, float(t))[2] for t in ts])
    dv = np.linalg.norm(np.diff(vs, axis=0), axis=1)
    da = np.linalg.norm(np.diff(acc, axis=0), axis=1)
    assert dv.max() <= h * a_max + tol, f"V={V}: v step {dv.max()} at t={ts[dv.argmax()]}"
    assert da.max() <= h * j_max + tol, f"V={V}: a step {da.max()} at t={ts[da.argmax()]}"


@pytest.mark.parametrize("V", SPEEDS)
def test_C2_phases(V):
    """Supporting check of SPEC 10.7: phase names at interior times are start, up, settle, ramp_up, cruise,
    ramp_down, hold (exact, definition), and the take-off is the shortened stage 1 one: (0, 0, 0.3) held to t = 1 s,
    (0, 0, 1.2) from t = 3 s (1e-9)."""
    from drone.trajectory import course_b_mission

    m = course_b_mission(V)
    T_r = _ramp_time(V)
    tc0, tc1 = _cruise_window(V)
    expected = [(0.5, "start"), (2.0, "up"), (3.5, "settle"), (4.0 + T_r / 2, "ramp_up"),
                (0.5 * (tc0 + tc1), "cruise"), (tc1 + T_r / 2, "ramp_down"), (tc1 + T_r + 1.0, "hold")]
    for t, name in expected:
        assert m.phase(t) == name, f"V={V}: phase({t}) = {m.phase(t)!r}, expected {name!r}"
    np.testing.assert_allclose(m.sample(0.5).p, [0.0, 0.0, 0.3], atol=1e-9, rtol=0)
    np.testing.assert_allclose(m.sample(1.0).p, [0.0, 0.0, 0.3], atol=1e-9, rtol=0)
    np.testing.assert_allclose(m.sample(3.0).p, [0.0, 0.0, NOMINAL_Z], atol=1e-9, rtol=0)
    np.testing.assert_allclose(m.sample(3.5).p, [0.0, 0.0, NOMINAL_Z], atol=1e-9, rtol=0)


# --------------------------------------------------------------------------------------------------
# C3: blind equals the base reference
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("V", SPEEDS)
def test_C3_blind_replanner_is_base(V):
    """C3 (planner part): ``MultiWallReplanner(course_b_mission(V))`` ticked every 2 ms with no estimates (blind)
    samples exactly ``course_b_mission(V)``: p, v, a and phase at every step, through all wall switches and 0.5 s
    past the end; the total time is unchanged. Exact (nothing seen, nothing changes: a switch with no estimate
    re-plans to the nominal centre, i.e. zero offset)."""
    from drone.perception import MultiWallReplanner
    from drone.trajectory import course_b_mission

    base = course_b_mission(V)
    planner = MultiWallReplanner(course_b_mission(V))
    assert planner.total_time == base.total_time
    n = int(round((base.total_time + 0.5) / DT))
    for k in range(n):
        t = k * DT
        planner.tick(t, [None, None, None])
        for name, a, b in zip("pva", _pva(planner, t), _pva(base, t)):
            np.testing.assert_array_equal(a, b, err_msg=f"V={V}: {name} differs at t={t}")
        assert planner.phase(t) == base.phase(t)


def test_C3_blind_run_reference_is_base():
    """C3 (run part): blind (perfect(0)) with all openings at (0, 1.2), geometric controller, course_b scene,
    V = 3.5: the logged reference equals ``course_b_mission(3.5).sample(t).p`` at every step (exact)."""
    from drone.perception import perfect
    from drone.sim import run
    from drone.trajectory import course_b_mission

    V = 3.5
    log = run(_geometric(_params()), course_b_mission(V), model=_course_b_model(), seed=0,
              perception=(perfect(0.0), _make_openings([(0.0, NOMINAL_Z)] * 3)))
    base = course_b_mission(V)
    t = np.asarray(log.t, float)
    assert t[-1] >= base.total_time - 2 * DT, "the run must cover the whole mission"
    expected = np.array([np.asarray(base.sample(float(ti)).p, float) for ti in t])
    np.testing.assert_array_equal(np.asarray(log.p_ref, float), expected)


# --------------------------------------------------------------------------------------------------
# C4: sensor and planner across walls
# --------------------------------------------------------------------------------------------------

C4_V = 3.5
C4_OPENINGS = ((0.3, 1.35), (-0.4, 1.05), (0.2, 1.3))


def _target_of(op):
    return np.array([float(op.y), float(op.z) - NOMINAL_Z])


def _drive(openings, V=C4_V, D=6.0, until_x=None, on_step=None):
    """Drive ``MultiStereoSensor(perfect(D))`` and ``MultiWallReplanner`` with the drone on the nominal reference,
    in the order of SPEC 10.7 (sensor.step, tick, update for each changed wall). ``on_step(k, t, x, changed,
    results, sensor, planner)`` is called after each step; ``results`` maps changed wall index -> update's return."""
    from drone.perception import MultiStereoSensor, MultiWallReplanner, perfect
    from drone.trajectory import course_b_mission

    base = course_b_mission(V)
    sensor = MultiStereoSensor(perfect(D), openings, seed=0, dt=DT)
    planner = MultiWallReplanner(course_b_mission(V))
    k = 0
    while True:
        t = k * DT
        p = np.asarray(base.sample(t).p, float)
        if until_x is not None and p[0] >= until_x:
            break
        changed = list(sensor.step(k, p))
        planner.tick(t, sensor.estimates)
        results = {i: bool(planner.update(t, i, sensor.estimates[i])) for i in changed}
        if on_step is not None and on_step(k, t, float(p[0]), changed, results, sensor, planner):
            break
        k += 1
        if t > base.total_time:
            break
    return sensor, planner, base


def test_C4_first_target_is_wall1():
    """C4 (first target): perfect sensor, D = 6, V = 3.5. At step 0 the drone is at x = 0, so only wall 1
    (dx = 4 m) is in range: ``step`` returns [0], walls 2 and 3 have no estimate, and after that step the planner's
    target is wall 1's centre offset (y_1, z_1 - 1.2) within 1e-12 m (no noise, zero latency). Its estimate equals
    the true centre (1e-12 m). Exact / 1e-12 (definition, SPEC 10.2)."""
    openings = _make_openings(C4_OPENINGS)
    seen = {}

    def first(k, t, x, changed, results, sensor, planner):
        seen["changed"] = changed
        seen["estimates"] = [None if e is None else np.array(e, float) for e in sensor.estimates]
        seen["target"] = np.array(planner.target, float)
        seen["active"] = planner.active_wall(t)
        return True

    _drive(openings, on_step=first)
    assert seen["changed"] == [0], f"step 0 changed walls {seen['changed']} (only wall 1 is in range)"
    assert seen["estimates"][1] is None and seen["estimates"][2] is None
    np.testing.assert_allclose(seen["estimates"][0], [WALLS[0], *C4_OPENINGS[0]], atol=1e-12, rtol=0)
    assert seen["active"] == 0
    np.testing.assert_allclose(seen["target"], _target_of(openings[0]), atol=1e-12, rtol=0,
                               err_msg="first target is not wall 1's centre")


def test_C4_switches_walls_and_ignores_other_walls():
    """C4: perfect sensor, D = 6, V = 3.5, drone on the nominal reference.
    - While wall 1 is active (nominal x < 4.35 m) the target stays wall 1's centre offset (1e-12 m).
    - At the first step with nominal x >= 4.35 m the active wall is 1 (0-based), the planner re-plans at that step
      and the target is wall 2's centre offset (1e-12 m); it stays so until x >= 8.35 m.
    - Frames of wall 3 (in range from x = 6 m) taken while wall 2 is targeted do not change the plan: each such
      ``update`` returns False and the target, deadline, re-plan times and samples ahead are unchanged (exact).
      At least one such frame must occur.
    - Likewise frames of wall 2 taken while wall 1 is active return False.
    - At x >= 8.35 m the target becomes wall 3's centre; after x >= 12.35 m ``active_wall`` is None.
    Tolerances 1e-12 m / exact (definition, SPEC 10.2 and 10.7)."""
    openings = _make_openings(C4_OPENINGS)
    targets = [_target_of(o) for o in openings]
    log = {"switch": {}, "wrong_wall_true": [], "wall3_frames": 0, "wall2_frames_w1": 0, "bad_target": [],
           "plan_changed": [], "after_last": []}
    state = {"prev_active": 0}

    def check(k, t, x, changed, results, sensor, planner):
        active = planner.active_wall(t)
        expected_active = next((i for i, wx in enumerate(WALLS) if x < wx + MARGIN), None)
        assert active == expected_active, f"active_wall({t}) = {active} at nominal x = {x}, expected {expected_active}"
        if active is None:
            log["after_last"].append(t)
            return len(log["after_last"]) > 50
        if active != state["prev_active"]:
            log["switch"][active] = (t, x, list(planner.replan_times))
            state["prev_active"] = active
        if not np.allclose(np.asarray(planner.target, float), targets[active], atol=1e-12, rtol=0):
            log["bad_target"].append((t, x, active, np.asarray(planner.target, float).tolist()))
        for i, res in results.items():
            if i != active and res:
                log["wrong_wall_true"].append((t, x, active, i))
        if active == 0 and 1 in changed:
            log["wall2_frames_w1"] += 1
        if active == 1 and 2 in changed:
            log["wall3_frames"] += 1
        return False

    # First pass: targets per active wall, switches, and wrong-wall updates.
    _drive(openings, on_step=check)
    assert not log["bad_target"], f"target is not the active wall's centre at (t, x, active, target): " \
                                  f"{log['bad_target'][:5]} ({len(log['bad_target'])} steps)"
    for w in (1, 2):
        assert w in log["switch"], f"no switch to wall {w + 1}"
        t_sw, x_sw, rt = log["switch"][w]
        assert rt and abs(rt[-1] - t_sw) <= 1e-12, f"no re-plan at the switch to wall {w + 1} (t = {t_sw}): {rt}"
        assert x_sw >= WALLS[w - 1] + MARGIN and x_sw - C4_V * DT < WALLS[w - 1] + MARGIN
    assert log["wall2_frames_w1"] >= 1, "no frame of wall 2 arrived while wall 1 was active (test is vacuous)"
    assert log["wall3_frames"] >= 1, "no frame of wall 3 arrived while wall 2 was targeted (test is vacuous)"
    assert not log["wrong_wall_true"], f"update for a non-active wall re-planned: {log['wrong_wall_true'][:5]}"
    assert log["after_last"], "the drive never passed the last wall"

    # Second pass: a wall-3 frame while wall 2 is targeted leaves the plan exactly unchanged.
    from drone.perception import MultiStereoSensor, MultiWallReplanner, perfect
    from drone.trajectory import course_b_mission

    base = course_b_mission(C4_V)
    sensor = MultiStereoSensor(perfect(6.0), openings, seed=0, dt=DT)
    planner = MultiWallReplanner(course_b_mission(C4_V))
    checked = 0
    for k in range(int(base.total_time / DT)):
        t = k * DT
        p = np.asarray(base.sample(t).p, float)
        changed = list(sensor.step(k, p))
        planner.tick(t, sensor.estimates)
        for i in changed:
            if planner.active_wall(t) == 1 and i == 2:
                ahead = [t + 0.05, t + 0.3, t + 1.0]
                before = (np.array(planner.target, float), planner.deadline, list(planner.replan_times),
                          [_pva(planner, ta) for ta in ahead])
                res = planner.update(t, i, sensor.estimates[i])
                assert not res, f"a wall-3 frame re-planned while wall 2 was targeted (t = {t})"
                after = (np.array(planner.target, float), planner.deadline, list(planner.replan_times),
                         [_pva(planner, ta) for ta in ahead])
                np.testing.assert_array_equal(after[0], before[0])
                assert after[1] == before[1] and after[2] == before[2], (before[1:3], after[1:3])
                for pb, pa in zip(before[3], after[3]):
                    for xb, xa in zip(pb, pa):
                        np.testing.assert_array_equal(xa, xb)
                checked += 1
            else:
                planner.update(t, i, sensor.estimates[i])
        if p[0] >= WALLS[1] + MARGIN:
            break
    assert checked >= 1, "no wall-3 frame while wall 2 was targeted"


# --------------------------------------------------------------------------------------------------
# C5: feasibility at low speed
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [_geometric, _lqr], ids=["geometric", "lqr"])
def test_C5_low_speed_full_preview_is_feasible(make):
    """C5: perfect(16), V = 1.5, seeds 0-19 (openings ``sample_openings(i)``): geometric and LQR succeed on 20/20.
    Why: the task must be easy when slow and fully seen, or the course measures the planner, not the controllers."""
    from drone.perception import perfect
    from drone.sweep import run_course_b_sweep

    rows = run_course_b_sweep(make, {"perfect(16)": (1.5, perfect(16.0))}, 20, processes=1)
    assert len(rows) == 20
    assert sorted(r["seed"] for r in rows) == list(range(20))
    assert all(r["label"] == "perfect(16)" and float(r["V"]) == 1.5 for r in rows)
    failed = [(r["seed"], r.get("openings"), r.get("max_error"), r.get("wall_contacts"), r.get("walls_passed"))
              for r in rows if not r["success"]]
    assert not failed, f"failed (seed, openings, max_error, wall_contacts, walls_passed): {failed}"


# --------------------------------------------------------------------------------------------------
# C6: seeded
# --------------------------------------------------------------------------------------------------

def test_C6_same_seed_identical_run():
    """C6 (first half): the same seed gives an identical run (exact): two clear-weather course B runs at V = 3.5,
    6 s long, seed 5, openings ``sample_openings(5)``, produce identical logs (every field)."""
    from drone.perception import WEATHER, sample_openings
    from drone.sim import run
    from drone.trajectory import course_b_mission

    params = _params()
    logs = [run(_geometric(params), course_b_mission(3.5), model=_course_b_model(), duration=6.0, seed=5,
                perception=(WEATHER["clear"], sample_openings(5))) for _ in range(2)]
    _assert_logs_identical(*logs)


def test_C6_different_seeds_give_different_openings():
    """C6 (second half): different seeds give different openings (not equal): seeds 0-19 give 20 distinct opening
    triples. Supporting (SPEC 10.7, exact draw order): ``sample_openings(seed)`` is ``default_rng(seed)`` drawn as
    y1, z1, y2, z2, y3, z3 in the 9.1 ranges, x = 4, 8, 12 (1e-12 m: uniform(a, b) vs a + (b - a) U differ only by
    round-off). ``MultiStereoSensor`` noise depends on the seed: two seeds give different noisy estimates."""
    from drone.perception import MultiStereoSensor, SensorSpec, sample_openings

    triples = [sample_openings(i) for i in range(20)]
    keys = {tuple((float(o.y), float(o.z)) for o in tr) for tr in triples}
    assert len(keys) == 20, "two seeds gave the same openings"
    assert sample_openings(3) == sample_openings(3)
    for i, tr in enumerate(triples):
        assert len(tr) == 3
        rng = np.random.default_rng(i)
        for o, wx in zip(tr, WALLS):
            y = rng.uniform(-0.5, 0.5)
            z = 1.2 + rng.uniform(-0.2, 0.2)
            assert abs(float(o.x) - wx) <= 1e-12, (i, o)
            assert -0.5 <= o.y <= 0.5 and 1.0 <= o.z <= 1.4, (i, o)
            assert abs(o.y - y) <= 1e-12 and abs(o.z - z) <= 1e-12, (i, o, y, z)

    openings = _make_openings(C4_OPENINGS)
    est = []
    for seed in (1, 2):
        s = MultiStereoSensor(SensorSpec(8.0, sigma_d=0.3), openings, seed=seed, dt=DT)
        s.step(0, np.array([0.0, 0.0, 1.2]))
        assert len(s.sensors) == 3
        assert s.estimates[0] is not None
        est.append(np.asarray(s.estimates[0], float))
    assert not np.array_equal(est[0], est[1])


# --------------------------------------------------------------------------------------------------
# C7: stability of the reference under weather at speed
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("level", WEATHER_LEVELS)
def test_C7_reference_stays_bounded(level):
    """C7: E4 (V = 3.5), geometric controller, every weather level, 20 seeds (seed i, openings
    ``sample_openings(i)``), full course B: the reference offset o = p_ref - course_b_mission(3.5).sample(t).p (y, z)
    stays within the clamp |o_y| <= 1.0 m, |o_z| <= 0.6 m, and the second-difference acceleration offset
    (o[i+1] - 2 o[i] + o[i-1]) / dt^2, (y, z) norm, stays within 3 a_max = 15 m/s^2 (as stated; as W18). The clamp
    bound gets a 1e-12 m round-off allowance (an offset held at the clamp is recovered by subtracting two numbers of
    order 1 m), as W18 / SPEC 9.10."""
    from drone.perception import WEATHER, sample_openings
    from drone.sim import run
    from drone.trajectory import course_b_mission

    V = 3.5
    params = _params()
    base = course_b_mission(V)
    spec = WEATHER[level]
    bad = []
    for seed in range(20):
        log = run(_geometric(params), course_b_mission(V), model=_course_b_model(), seed=seed,
                  perception=(spec, sample_openings(seed)))
        t = np.asarray(log.t, float)
        np.testing.assert_allclose(np.diff(t), DT, atol=1e-9, err_msg="log not sampled every simulation step")
        o = np.asarray(log.p_ref, float)[:, 1:] - np.array([np.asarray(base.sample(float(ti)).p, float)[1:]
                                                             for ti in t])
        oddot = (o[2:] - 2.0 * o[1:-1] + o[:-2]) / DT ** 2
        max_y, max_z = float(np.max(np.abs(o[:, 0]))), float(np.max(np.abs(o[:, 1])))
        max_a = float(np.max(np.linalg.norm(oddot, axis=1)))
        if max_y > CLAMP_Y + 1e-12 or max_z > CLAMP_Z + 1e-12 or max_a > 3 * A_MAX:
            bad.append((seed, round(max_y, 4), round(max_z, 4), round(max_a, 3)))
    assert not bad, f"{level}: (seed, max|o_y|, max|o_z|, max|o_ddot|) outside the C7 bounds: {bad}"


# --------------------------------------------------------------------------------------------------
# C8: faster must not be easier
# --------------------------------------------------------------------------------------------------

def _load_speed_rows():
    if not SPEED_JSON.is_file():
        pytest.fail(f"{SPEED_JSON} does not exist: run `python run_course_b.py --experiment speed` first "
                    "(SPEC 10.4). C8 fails rather than skips without it.")
    data = json.loads(SPEED_JSON.read_text())
    if not (isinstance(data, dict) and data and all(isinstance(v, list) for v in data.values())):
        pytest.fail(f"{SPEED_JSON}: expected {{controller: [rows]}}, got top-level "
                    f"{type(data).__name__} {list(data)[:10] if isinstance(data, dict) else ''}")
    return data


def test_C8_slow_at_least_as_successful_as_fast():
    """C8: for each controller in ``results/course_b_speed.json``, E3 success at V = 1.5 is at least success at
    V = 4.5 (comparison >=). Why: faster must not be easier on average; a violation is investigated, not hidden.
    Also checks the file covers six controllers with 20 runs at each of V = 1.5 and V = 4.5 (SPEC 10.4)."""
    data = _load_speed_rows()
    assert len(data) == 6, f"expected six controllers (SPEC 10.4), found {sorted(data)}"
    report, bad = [], []
    for ctrl, rows in data.items():
        for r in rows:
            assert {"label", "V", "success"} <= set(r), f"{ctrl}: row keys {sorted(r)}"
        at = {V: [r for r in rows if abs(float(r["V"]) - V) < 1e-9] for V in (1.5, 4.5)}
        for V, rs in at.items():
            assert len(rs) == 20, f"{ctrl}: {len(rs)} runs at V = {V} (SPEC 10.4: 20)"
        slow = sum(bool(r["success"]) for r in at[1.5]) / 20
        fast = sum(bool(r["success"]) for r in at[4.5]) / 20
        report.append(f"{ctrl}: V=1.5 {slow:.2f}, V=4.5 {fast:.2f}")
        if slow < fast:
            bad.append(ctrl)
    assert not bad, f"success at V = 4.5 above V = 1.5 for {bad}: " + "; ".join(report)
