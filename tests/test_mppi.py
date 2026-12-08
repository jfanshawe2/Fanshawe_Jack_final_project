"""Stage 2 (MPPI): oracles M1-M7 of SPEC.md section 6 section 6.3.

Written from SPEC.md and SPEC.md section 6 alone; ``drone/mppi_core.py`` and ``drone/controllers/mppi.py`` were not
read. Stage 1 public interfaces (model, state, mixer, trajectory, sim, ``hover_linearization``) are used as
documented in SPEC.md section 2.

Test choices not fixed by the SPEC (each documented where it is used):
- M1/M2/M3: ``internal_rollout`` layout from SPEC_MPPI 6.2: x = [p, v, R row-major], n = 15, X (H + 1, 15).
- M3: rate-loop gain k_w = 20 1/s in the MuJoCo replay; gentle commands (|w| <= 0.3 rad/s, thrust within 3% of mg).
- M4: dt = 0.04 s ZOH model, Q, R, horizon, noise and lambda in ``_M4_*`` constants below.
"""

import mujoco
import numpy as np
import pytest

from conftest import hover_mission

N_STATE = 15  # SPEC_MPPI 6.2: [p (3), v (3), R row-major (9)]


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------

def _x(p, v=(0.0, 0.0, 0.0), R=None):
    """Internal-model state in the SPEC_MPPI 6.2 layout: [p, v, R row-major]."""
    R = np.eye(3) if R is None else np.asarray(R, float)
    return np.concatenate([np.asarray(p, float), np.asarray(v, float), R.reshape(9)])


def _rollout(params, x0, U, dt):
    """Call ``internal_rollout`` and check the documented output shape (H + 1, 15) with X[0] = x0."""
    from drone.controllers.mppi import internal_rollout

    U = np.asarray(U, float)
    X = np.asarray(internal_rollout(params, x0, U, dt), float)
    assert X.shape == (U.shape[0] + 1, N_STATE), (
        f"internal_rollout returned shape {X.shape}; SPEC_MPPI 6.2 says (H + 1, 15) = {(U.shape[0] + 1, N_STATE)}"
    )
    np.testing.assert_array_equal(X[0], x0, err_msg="SPEC_MPPI 6.2: X[0] must equal x0")
    return X


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# --------------------------------------------------------------------------------------------------
# M1, M2: the internal model alone
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("yaw", [0.0, 0.7])
def test_M1_internal_model_hover(params, yaw):
    """M1: f = mg, w = 0 for 1 s from rest keeps p and R fixed, 1e-9 (exact algebra).

    dt = 0.04 s (the default plan_dt), H = 25 steps = 1 s. Also run from a yawed attitude: yaw does not tilt the
    thrust, so hover must still hold exactly. The 1e-9 bound is applied to p (m), v (m/s) and each entry of R."""
    dt, H = 0.04, 25
    p0 = np.array([0.3, -0.2, 1.0])
    R0 = _Rz(yaw)
    x0 = _x(p0, R=R0)
    U = np.tile([params.mass * params.g, 0.0, 0.0, 0.0], (H, 1))
    X = _rollout(params, x0, U, dt)
    assert np.max(np.abs(X[:, 0:3] - p0)) < 1e-9, f"p drifted by {np.max(np.abs(X[:, 0:3] - p0)):.3g} m"
    assert np.max(np.abs(X[:, 3:6])) < 1e-9, f"v drifted to {np.max(np.abs(X[:, 3:6])):.3g} m/s"
    assert np.max(np.abs(X[:, 6:15] - R0.reshape(9))) < 1e-9, "R changed at hover"


def test_M2_internal_model_free_fall(params):
    """M2: motors off (f = 0, w = 0), z(t) = z0 - g t^2 / 2 at the grid points t_k = k dt.

    The integrator is semi-implicit Euler (SPEC_MPPI 6.2), not exact for constant acceleration, so the
    tolerance is the SPEC's g dt t / 2 (plus 1e-9 for round-off, the M1 exact-algebra allowance). x and y must
    stay at their start values to 1e-9 (no force acts sideways)."""
    dt, H = 0.04, 25
    z0 = 2.0
    g = params.g
    X = _rollout(params, _x([0.1, -0.1, z0]), np.zeros((H, 4)), dt)
    t = np.arange(H + 1) * dt
    err = np.abs(X[:, 2] - (z0 - 0.5 * g * t**2))
    bound = 0.5 * g * dt * t + 1e-9
    worst = int(np.argmax(err - bound))
    assert np.all(err <= bound), f"t = {t[worst]:.2f} s: |z error| {err[worst]:.6g} m > {bound[worst]:.6g} m"
    np.testing.assert_allclose(X[:, 0:2], np.tile([0.1, -0.1], (H + 1, 1)), atol=1e-9, rtol=0)
    # Falling, not rising: the oracle is not met by a model that ignores gravity at small t.
    assert X[-1, 2] < z0 - 4.0


def test_internal_model_layout_and_axes(params):
    """Supporting check of the SPEC_MPPI 6.2 layout and model (exact algebra, 1e-9).

    (a) Constant yaw rate wz from R = I: R(t) = Rz(wz t) at the grid points, read row-major (R <- R exp([w]x dt)
        is exact for constant w). A column-major R would show Rz(-wz t).
    (b) Pitched by theta about body y (R = Ry(theta), so R e3 = (sin theta, 0, cos theta)) with f = mg / cos theta:
        one step gives v = (g tan theta, 0, 0) dt, then p += v dt. Reading R e3 as a row instead of a column of R
        would push along -x."""
    dt, H, wz = 0.04, 10, 0.5
    X = _rollout(params, _x([0, 0, 1]), np.tile([params.mass * params.g, 0.0, 0.0, wz], (H, 1)), dt)
    for k in range(H + 1):
        np.testing.assert_allclose(X[k, 6:15], _Rz(wz * k * dt).reshape(9), atol=1e-9, rtol=0,
                                   err_msg=f"R at step {k} is not Rz(wz t) read row-major")

    th = 0.2
    f = params.mass * params.g / np.cos(th)
    X = _rollout(params, _x([0, 0, 1], R=_Ry(th)), np.array([[f, 0.0, 0.0, 0.0]]), dt)
    v1 = np.array([params.g * np.tan(th), 0.0, 0.0]) * dt
    np.testing.assert_allclose(X[1, 3:6], v1, atol=1e-9, rtol=0)
    np.testing.assert_allclose(X[1, 0:3], np.array([0, 0, 1.0]) + v1 * dt, atol=1e-9, rtol=0)


# --------------------------------------------------------------------------------------------------
# M3: internal model vs MuJoCo (air off)
# --------------------------------------------------------------------------------------------------

M3_KW = 20.0  # 1/s. Test choice: the SPEC does not give k_w; a stiff rate loop keeps the lag small (tau = 50 ms).


def test_M3_internal_model_vs_mujoco(params):
    """M3: internal model vs MuJoCo with air off, same command sequence for 0.5 s from hover: position within 5 cm.

    Commands, piecewise constant on dt = 0.04 s (the default plan_dt), H = 13 steps (0.52 s, covers 0.5 s):
    f = mg (1 + 0.03 sin(2 pi t / 0.5)), wx = 0.3 sin(2 pi t / 0.5), wy = 0.3 sin(pi t / 0.52),
    wz = 0.1 sin(pi t / 0.52) rad/s (gentle).
    In MuJoCo they go through the SPEC_MPPI 6.2 rate loop M = J k_w (w_plan - w) + w x J w with k_w = 20 1/s,
    then ``thrusts_from_wrench``; the thrusts must stay unclipped. Positions are compared at every plan grid
    point (``State.p`` is the COM, as is the internal model's p). The MuJoCo drone must also move more than
    2 cm sideways, so the comparison is not passed by standing still."""
    from drone.mixer import thrusts_from_wrench
    from drone.model import build_model, params_from_model
    from drone.state import get_state, set_state

    from conftest import set_thrusts

    m = build_model(scene="empty")
    m.opt.density, m.opt.viscosity = 0.0, 0.0
    par = params_from_model(m)
    J = np.asarray(par.J, float)
    dt, H = 0.04, 13
    steps_per = int(round(dt / m.opt.timestep))
    assert steps_per * m.opt.timestep == pytest.approx(dt, abs=1e-12)

    tk = np.arange(H) * dt
    U = np.zeros((H, 4))
    U[:, 0] = par.mass * par.g * (1.0 + 0.03 * np.sin(2 * np.pi * tk / 0.5))
    U[:, 1] = 0.3 * np.sin(2 * np.pi * tk / 0.5)
    # Rates start at zero and stay small: a step in w_z at t = 0 asks the weak rotor-drag yaw moment for more than
    # the rotors can give and clips a thrust, which would make the comparison unfair.
    U[:, 2] = 0.3 * np.sin(np.pi * tk / 0.52)
    U[:, 3] = 0.1 * np.sin(np.pi * tk / 0.52)

    p0 = np.array([0.0, 0.0, 1.0])
    d = mujoco.MjData(m)
    set_state(m, d, p0)
    s = get_state(m, d)
    x0 = _x(s.p, s.v, s.R)
    X = _rollout(par, x0, U, dt)

    worst, P = 0.0, [np.array(s.p, float)]
    for k in range(H):
        for _ in range(steps_per):
            s = get_state(m, d)
            w = np.asarray(s.w, float)
            M = J @ (M3_KW * (U[k, 1:] - w)) + np.cross(w, J @ w)
            T = np.asarray(thrusts_from_wrench(par, U[k, 0], M), float)
            assert np.all(T > par.t_min + 1e-6) and np.all(T < par.t_max - 1e-6), f"thrusts clipped: {T}"
            set_thrusts(m, d, T)
            mujoco.mj_step(m, d)
        p = np.array(get_state(m, d).p, float)
        P.append(p)
        worst = max(worst, float(np.linalg.norm(p - X[k + 1, 0:3])))
    P = np.array(P)
    assert np.max(np.linalg.norm(P[:, 0:2] - p0[0:2], axis=1)) > 0.02, "commands too weak to test the model"
    assert worst < 0.05, f"internal model vs MuJoCo: worst position gap {worst:.4f} m"


# --------------------------------------------------------------------------------------------------
# M4: LQR answer key on the discrete linear hover model
# --------------------------------------------------------------------------------------------------

# Test choices (not fixed by the SPEC):
_M4_DT = 0.04  # s, zero-order hold, the default plan_dt
_M4_Q = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1])  # [p, v, rpy, w]
_M4_R = np.diag([1.0, 10.0, 10.0, 10.0])  # [df, Mx, My, Mz]
_M4_H = 25  # planning horizon steps (1 s, the default horizon)
_M4_STEPS = 50  # closed-loop steps (2 s)
_M4_SIGMA = np.array([0.5, 0.02, 0.02, 0.02])  # N, N m, N m, N m
_M4_LAM = 1.0
_M4_SEEDS = range(5)


def _m4_problem(params):
    """Discrete linear hover model (ZOH of ``hover_linearization``), DARE solution P and LQR gain K."""
    from scipy.linalg import expm, solve_discrete_are

    from drone.controllers.lqr import hover_linearization

    A, B = (np.asarray(a, float) for a in hover_linearization(params))
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * _M4_DT)
    Ad, Bd = E[:n, :n], E[:n, n:]
    P = solve_discrete_are(Ad, Bd, _M4_Q, _M4_R)
    K = np.linalg.solve(_M4_R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return Ad, Bd, P, K


def _stage(x, u):
    return float(x @ _M4_Q @ x + u @ _M4_R @ u)


def test_M4_lqr_answer_key(params):
    """M4: on the discrete linear hover model with quadratic cost, MPPI's closed-loop cost from a 0.3 m offset is
    at least the LQR cost minus 1%, and its excess over LQR shrinks from K = 64 to K = 4096 (mean of 5 seeds).

    Closed-loop cost J = sum_{t < 50} (x'Qx + u'Ru) + x_50' P x_50 from x0 = 0.3 m along x (the full chain
    x -> pitch -> w_y -> M_y), with P the DARE solution. For LQR this equals x0' P x0 (checked to 1e-9 relative).
    MPPI uses ``mppi_update`` with the same dynamics, stage cost and terminal cost x'Px, no input limits, plan
    started at zeros (hover), receding horizon with ``shift``; it applies U[0] each step. Noise sigma =
    [0.5 N, 0.02, 0.02, 0.02 N m], lambda = 1, horizon 25 steps, seeds 0-4 with numpy default_rng."""
    from drone.mppi_core import mppi_update, shift

    Ad, Bd, P, K = _m4_problem(params)
    x0 = np.zeros(12)
    x0[0] = 0.3

    x, J_lqr = x0.copy(), 0.0
    for _ in range(_M4_STEPS):
        u = -K @ x
        J_lqr += _stage(x, u)
        x = Ad @ x + Bd @ u
    J_lqr += float(x @ P @ x)
    assert J_lqr == pytest.approx(float(x0 @ P @ x0), rel=1e-9), "harness check: LQR cost must equal x0'Px0"

    def dynamics(X, V):
        return X @ Ad.T + V @ Bd.T

    def cost(X, V, k):
        return np.sum((X @ _M4_Q) * X, axis=1) + np.sum((V @ _M4_R) * V, axis=1)

    def terminal(X):
        return np.sum((X @ P) * X, axis=1)

    def mppi_cost(n_samples, seed):
        rng = np.random.default_rng(seed)
        U = np.zeros((_M4_H, 4))
        x, J = x0.copy(), 0.0
        for _ in range(_M4_STEPS):
            U, info = mppi_update(U, x, dynamics, cost, _M4_SIGMA, _M4_LAM, n_samples, rng, terminal=terminal)
            U = np.asarray(U, float)
            assert U.shape == (_M4_H, 4)
            w = np.asarray(info["weights"], float)
            assert w.shape == (n_samples,) and np.asarray(info["costs"]).shape == (n_samples,)
            assert abs(w.sum() - 1.0) < 1e-9 and np.all(w >= 0.0)
            u = U[0].copy()
            J += _stage(x, u)
            x = Ad @ x + Bd @ u
            U = np.asarray(shift(U), float)
        return J + float(x @ P @ x)

    costs = {Kn: np.array([mppi_cost(Kn, s) for s in _M4_SEEDS]) for Kn in (64, 4096)}
    for Kn, c in costs.items():
        assert np.all(c >= 0.99 * J_lqr), f"K = {Kn}: MPPI cost {c.min():.4f} below LQR {J_lqr:.4f} minus 1%"
    excess = {Kn: float(np.mean(c) - J_lqr) for Kn, c in costs.items()}
    assert excess[4096] < excess[64], (
        f"excess over LQR (J_lqr = {J_lqr:.4f}) did not shrink: K=64 {excess[64]:.4f}, K=4096 {excess[4096]:.4f}"
    )


def test_shift_drops_first_repeats_last():
    """Supporting check of SPEC_MPPI 6.2 ``shift``: drops the first step and repeats the last (exact)."""
    from drone.mppi_core import shift

    U = np.arange(12.0).reshape(4, 3)
    out = np.asarray(shift(U.copy()))
    np.testing.assert_array_equal(out, np.array([U[1], U[2], U[3], U[3]]))


# --------------------------------------------------------------------------------------------------
# M5-M7: the controller in MuJoCo
# --------------------------------------------------------------------------------------------------

def test_M5_seeded_runs_identical():
    """M5: two runs with the same seed give identical logs (exact): 1 s hover at (0, 0, 1) on the empty scene,
    fresh model and controller per run, ``MPPIController(params, mission, seed=0)``. Compared exactly: t, p, v,
    rpy and commanded thrusts T."""
    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.sim import run

    logs = []
    for _ in range(2):
        model = build_model(scene="empty")
        params = params_from_model(model)
        mission = hover_mission((0.0, 0.0, 1.0), hold=1.0)
        logs.append(run(MPPIController(params, mission, seed=0), mission, model=model, p0=(0.0, 0.0, 1.0),
                        duration=1.0))
    a, b = logs
    for name in ("t", "p", "v", "rpy", "T"):
        assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), f"log.{name} differs"


M6_TARGET = np.array([0.0, 0.0, 1.0])
M6_P0 = (0.2, 0.1, 0.8)
M6_DURATION = 5.0


def test_M6_hover_hold():
    """M6: hover hold from (0.2, 0.1, 0.8) to (0, 0, 1) on the empty scene: position error after 5 s < 5 cm (looser
    than O8 because MPPI's sampling noise does not vanish). Error at the last logged sample, which must be within
    one control period of t = 5 s (as in the O8 test)."""
    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.sim import run

    model = build_model(scene="empty")
    params = params_from_model(model)
    mission = hover_mission(M6_TARGET, hold=M6_DURATION)
    log = run(MPPIController(params, mission), mission, model=model, p0=M6_P0, duration=M6_DURATION)
    t, p = np.asarray(log.t), np.asarray(log.p)
    assert np.linalg.norm(p[0] - np.asarray(M6_P0)) < 1e-3
    assert t[-1] == pytest.approx(M6_DURATION, abs=0.0021)
    err = np.linalg.norm(p[-1] - M6_TARGET)
    assert err < 0.05, f"MPPI: error after 5 s {err:.4f} m"


def test_M7_course():
    """M7: course with MPPI: success, zero wall contacts, max error < 0.3 m, final error < 5 cm, max tilt < 45 deg
    (same bar as O10). The controller is built with the mission it flies (it needs the path ahead)."""
    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.sim import metrics, run
    from drone.trajectory import course_mission

    model = build_model(scene="course")
    params = params_from_model(model)
    mission = course_mission()
    log = run(MPPIController(params, mission), mission, model=model)
    met = metrics(log)
    t = np.asarray(log.t)
    assert t[-1] >= mission.total_time - 0.0021, "run must cover the whole mission"
    assert int(np.sum(np.asarray(log.wall_contacts))) == 0, "wall contacts in the log"
    assert int(met["wall_contacts"]) == 0, f"metrics wall_contacts = {met['wall_contacts']}"
    assert met["max_error"] < 0.3, f"max error {met['max_error']:.4f} m"
    assert met["final_error"] < 0.05, f"final error {met['final_error']:.4f} m"
    assert met["max_tilt_deg"] < 45.0, f"max tilt {met['max_tilt_deg']:.2f} deg"
    assert bool(met["success"]) is True, f"success is False ({met})"
    assert np.asarray(log.p)[-1][0] > 3.6 + 0.25, "drone did not end past the wall"
