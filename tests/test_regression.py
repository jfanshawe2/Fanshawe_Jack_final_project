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
