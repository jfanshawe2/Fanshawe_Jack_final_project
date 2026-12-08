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


def test_stage2_R3_adaptive_temperature_hits_target_ess():
    """Stage 2 review R3: the adaptive temperature gives the requested effective sample size (within 1%), and equal
    costs give uniform weights."""
    import numpy as np

    from drone.mppi_core import _temperature_for_ess

    dS = np.random.default_rng(0).gamma(2.0, 30.0, size=1024)
    dS -= dS.min()
    for target in (8, 32, 256):
        w = np.exp(-dS / _temperature_for_ess(dS, target))
        ess = w.sum() ** 2 / np.sum(w**2)
        assert abs(ess - target) / target < 0.01
    w = np.exp(-np.zeros(64) / _temperature_for_ess(np.zeros(64), 32))
    assert np.allclose(w / w.sum(), 1 / 64)


def test_stage2_R2_mppi_controller_reusable_across_runs():
    """Stage 2 review R2: one MPPIController instance flown twice gives identical runs (reset between flights)."""
    import numpy as np

    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.sim import run
    from drone.trajectory import Mission

    m = build_model("empty")
    ms = Mission([((0, 0, 1.0), 0.0), ((0, 0, 1.2), 1.0)])
    c = MPPIController(params_from_model(m), ms)
    a, b = run(c, ms, model=m), run(c, ms, model=m)
    assert np.array_equal(a.p, b.p)


def test_F4_mppi_course_on_five_seeds():
    """F4: MPPI once passed the course on lucky seeds only (3/5 succeeded). The default controller must succeed on
    seeds 0-4 with the O10/M7 bars (no wall contact, max error < 0.3 m)."""
    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.sim import metrics, run
    from drone.trajectory import course_mission

    m = build_model("course")
    P = params_from_model(m)
    cm = course_mission()
    for seed in range(5):
        mt = metrics(run(MPPIController(P, cm, seed=seed), cm, model=m))
        assert mt["success"] and mt["wall_contacts"] == 0 and mt["max_error"] < 0.3, (seed, mt)


def test_stage3_ppo_tracks_random_missions():
    """Stage 3 review risk 3: P6 only checks 'no crash'. On the same 10 evaluation missions (seeds 1000-1009) the
    trained policy's mean RMS position error must be below 0.15 m (reviewer measured 4-11 cm). Set after the review;
    stricter than P6, not a pre-registered SPEC tolerance."""
    from pathlib import Path

    import numpy as np
    from stable_baselines3 import PPO

    from drone.rl_env import DroneTrackEnv

    path = Path(__file__).resolve().parent.parent / "models" / "ppo_one_drone.zip"
    assert path.exists(), f"trained model missing: {path}"
    model = PPO.load(str(path), device="cpu")
    env = DroneTrackEnv()
    rms = []
    for i in range(10):
        obs, _ = env.reset(seed=1000 + i)
        errs, done = [], False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(act)
            errs.append(np.linalg.norm(obs[0:3]))
            done = term or trunc
        rms.append(np.sqrt(np.mean(np.square(errs))))
    assert np.mean(rms) < 0.15, rms


def test_stage4_env_reset_restores_nominal_after_faulty_episode():
    """Stage 4 review nit 9: after a faulty episode, a reset with no faults gives the nominal drone exactly."""
    import numpy as np

    from drone.faults import Faults
    from drone.model import BODY
    from drone.rl_env import DroneTrackEnv

    env = DroneTrackEnv()
    env.reset(seed=0)
    bid = env.model.body(BODY).id
    nominal = (env.model.body_mass[bid].copy(), env.model.body_inertia[bid].copy(), env.model.actuator_gear.copy(),
               env.model.body_subtreemass[bid].copy())
    env.reset(seed=1, options={"faults": Faults(payload=0.7, motor_loss=0.5, wind=3.0)})
    for _ in range(20):
        env.step(np.zeros(4))
    assert env.model.body_mass[bid] != nominal[0]
    env.reset(seed=2, options={"faults": Faults()})
    assert env.model.body_mass[bid] == nominal[0]
    assert np.array_equal(env.model.body_inertia[bid], nominal[1])
    assert np.array_equal(env.model.actuator_gear, nominal[2])
    assert env.model.body_subtreemass[bid] == nominal[3]
    assert np.array_equal(env.model.opt.wind, np.zeros(3))


def test_stage4_mean_wind_direction_and_speed():
    """Stage 4 review nit 9: X7 did not check the mean wind. Over 200 s of the gust process the mean of opt.wind is
    along +y at the requested speed and the gust std is 0.3 * 3 = 0.9 m/s per axis.

    STAT: the standard error of an OU mean is sigma * sqrt(2 tau / T) = 0.9 * sqrt(2 / 200) = 0.09 m/s, so the 0.5 m/s
    bar is about 5.5 standard errors. (The first version averaged only 10 s, SE 0.40 m/s, and failed by chance at
    3.75 m/s; 40 seeds gave mean 3.075, sd 0.375. DEV_LOG F8.) A short sim run checks the wind reaches the model.
    """
    import numpy as np

    from drone.controllers.geometric import GeometricController
    from drone.faults import FaultRuntime, Faults
    from drone.model import build_model, params_from_model
    from drone.sim import run
    from drone.trajectory import Mission

    m = build_model("empty")
    rt = FaultRuntime(m, Faults(wind=3.0), seed=4)
    winds = []
    for _ in range(int(200.0 / m.opt.timestep)):
        rt.wind(m)
        winds.append(m.opt.wind.copy())
    winds = np.array(winds)
    mean, std = winds.mean(axis=0), winds.std(axis=0)
    assert abs(mean[1] - 3.0) < 0.5 and abs(mean[0]) < 0.5 and abs(mean[2]) < 0.5, mean
    assert np.all(np.abs(std - 0.9) < 0.2), std

    m2 = build_model("empty")
    seen = []
    run(GeometricController(params_from_model(m2)), Mission([((0, 0, 1.0), 0.0), ((0, 0, 1.0), 2.0)]), model=m2,
        faults=Faults(wind=3.0), seed=4, callback=lambda mm, dd: seen.append(mm.opt.wind.copy()))
    assert np.mean(seen, axis=0)[1] > 1.0, np.mean(seen, axis=0)


def test_stage4_sweep_reproducible_with_wind_and_mppi():
    """Stage 4 review nit 9: X8 only used payload; gust and MPPI seeding must also reproduce exactly."""
    from drone.sweep import run_sweep
    from run_faults import make_mppi

    a = run_sweep(make_mppi, "wind", [2.0], 1)
    b = run_sweep(make_mppi, "wind", [2.0], 1)
    assert a == b


def test_stage4b_yaw_weight_reaches_reward():
    """Stage 4b review item 7: the shipped many-drones policy was trained with yaw_weight = 1.0 (SPEC 7.6 attempt 4).
    P9's setup (still reference, yawed 90 deg, action 0) gives r = 1 - w_psi: 0.0 at w_psi = 1.0, 0.5 at the default.
    The train_ppo.py default is the environment's W_YAW. Tolerance 1e-3 as P9."""
    import numpy as np

    import train_ppo
    from drone.rl_env import W_YAW, DroneTrackEnv
    from drone.trajectory import Mission

    Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    opts = {"mission": Mission([((0, 0, 1.0), 0.0), ((0, 0, 1.0), 5.0)]), "perturb": False, "R": Rz90}
    for w, expected in ((1.0, 0.0), (None, 1.0 - W_YAW)):
        env = DroneTrackEnv() if w is None else DroneTrackEnv(yaw_weight=w)
        env.reset(seed=0, options=opts)
        r = env.step(np.zeros(4))[1]
        assert abs(r - expected) < 1e-3, (w, r)
    env = train_ppo.make_env(0, 0, yaw_weight=1.0)()
    assert env.yaw_weight == 1.0
    import inspect
    # by name, not position (adding max_speed after yaw_weight broke a positional check; DEV_LOG stage 6)
    assert inspect.signature(train_ppo.make_env).parameters["yaw_weight"].default == W_YAW


def test_stage5_moved_wall_is_solid():
    """DEV_LOG F11: after place_opening the walls must collide where they now are, not where they were compiled.
    Blind (perfect(0)) with the opening moved to y = 0.45: the drone flies the nominal path at y = 0 and must hit
    the moved right-hand wall (its inner face is at y = 0.05, inside the drone's 0.31 m half-span)."""
    import numpy as np

    from drone.controllers.geometric import GeometricController
    from drone.model import build_model, params_from_model
    from drone.perception import Opening, perfect
    from drone.sim import metrics, run
    from drone.trajectory import course_mission

    m = build_model("course")
    opening = Opening(0.45, 1.2)
    log = run(GeometricController(params_from_model(m)), course_mission(), model=m,
              perception=(perfect(0), opening))
    met = metrics(log, opening)
    assert met["wall_contacts"] > 0 and not met["success"], met
    assert np.all(log.p[:, 0] < 3.6 + 0.5), "drone passed through the moved wall"


def test_stage5_run_restores_controller_mission():
    """Stage 5 review minor bug 1: run(perception=...) swaps MPPI's mission for the re-planned one; it must put the
    original back, so a reused controller does not keep a stale plan."""
    from drone.controllers.mppi import MPPIController
    from drone.model import build_model, params_from_model
    from drone.perception import Opening, perfect
    from drone.sim import run
    from drone.trajectory import course_mission

    m = build_model("course")
    mission = course_mission()
    ctrl = MPPIController(params_from_model(m), mission, n_samples=64)
    run(ctrl, mission, model=m, perception=(perfect(8), Opening(0.3, 1.2)), duration=0.2)
    assert ctrl.mission is mission


def test_stage6_walls_passed_definition():
    """Stage 6 review item 1: walls_passed (SPEC 10.7) counts walls whose x the centre of mass crossed before the
    first wall contact, including a wall clipped just after the centre crossed it. Synthetic log, exact."""
    import numpy as np

    from drone.perception import sample_openings
    from drone.sim import Log, metrics

    x = np.linspace(0, 15, 1501)
    n = len(x)
    p = np.column_stack([x, np.zeros(n), np.full(n, 1.2)])
    walls = np.zeros(n, int)
    log = Log(t=x / 3.0, p=p, v=np.zeros((n, 3)), rpy=np.zeros((n, 3)), p_ref=p.copy(), T=np.zeros((n, 4)),
              tilt_deg=np.zeros(n), wall_contacts=walls, ground_contacts=np.zeros(n, int), phase=["cruise"] * n)
    ops = sample_openings(0)
    assert metrics(log, ops)["walls_passed"] == 3
    walls[int(np.argmax(x >= 12.156))] = 1          # clipped wall 3 just after the centre crossed x = 12
    assert metrics(log, ops)["walls_passed"] == 3 and not metrics(log, ops)["success"]
    walls[int(np.argmax(x >= 7.7))] = 1             # hit on the approach to wall 2
    assert metrics(log, ops)["walls_passed"] == 1
