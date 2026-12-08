"""Stage 3 (PPO): oracles P1-P8 of SPEC.md section 7.4 and P9-P10 of section 7.6 (reward v2, heading term).

Written from SPEC.md alone; ``drone/rl_env.py``, ``drone/controllers/ppo.py`` and ``train_ppo.py`` were not read.
Stage 1/2 public interfaces (model, state, trajectory, sim) are used as documented in SPEC.md section 2.

Test choices not fixed by the SPEC (each documented where it is used):
- Observation layout read as SPEC 7.1 lists it: [e_p (3), e_v (3), a_ref (3), R row-major (9), w (3), a_prev (4)].
- P2: 20 actions drawn from ``numpy.random.default_rng(0)`` uniform on [-1, 1]^4, reset seed 0.
- P3: checked twice. (a) ``PPOController`` driven by a real SB3 PPO model whose action head is zeroed, so the
  deterministic action is exactly 0; f and M are compared with m g and the rate-loop law at w_cmd = 0
  (k_w = 20 1/s, SPEC 7.1). (b) In the environment: one policy step of action 0 from rest on a still reference
  leaves the drone at rest (a thrust error of 1e-9 N would give |e_v| <= 1e-9 / m * 0.02 s; bound used 1e-9).
- P6: success = the episode ends by truncation, not termination; random policy seeded with
  ``env.action_space.seed(1000 + i)`` per mission.
- P6-P8: the model path is ``models/ppo_one_drone.zip`` relative to the repo root; missing -> ``pytest.fail``.
- P9: reset options are ``_still_options((0, 0, 1))`` plus ``"R": R_z(90 deg)`` (SPEC 7.6); w_psi = 0.5 as SPEC 7.6
  states it, so the expected reward is 0.5.
- P10: heading psi = atan2(R[1, 0], R[0, 0]) of ``drone.state.get_state(model, data).R``, recorded through the
  ``callback(model, data)`` of ``drone.sim.run`` (called after every step), on ``course_mission()`` on the course
  scene. Models: ``ppo_one_drone.zip`` and ``ppo_many_drones.zip`` with ``PPOController(params, path)`` (history 1),
  ``ppo_memory.zip`` with ``PPOController(params, path, history=25)``; missing -> ``pytest.fail``.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from conftest import REPO_ROOT, hover_mission

MODEL_PATH = Path(REPO_ROOT) / "models" / "ppo_one_drone.zip"
MANY_PATH = Path(REPO_ROOT) / "models" / "ppo_many_drones.zip"  # SPEC 8.4
MEMORY_PATH = Path(REPO_ROOT) / "models" / "ppo_memory.zip"  # SPEC 8.4
W_PSI = 0.5  # SPEC 7.6: heading weight
OBS_DIM = 25  # SPEC 7.1
POLICY_DT = 0.02  # SPEC 7.1: one action every 0.02 s
K_W = 20.0  # SPEC 7.1: rate-loop gain, 1/s


def _env(**kw):
    from drone.rl_env import DroneTrackEnv

    return DroneTrackEnv(**kw)


def _still_options(p):
    """SPEC 7.1 options for a still reference at ``p``, starting on it at rest and level."""
    from drone.trajectory import Mission

    p = tuple(float(x) for x in p)
    return {"mission": Mission([(p, 0.0), (p, 5.0)]), "p0": p, "perturb": False}


def _require_model():
    """P6-P8 need the trained model; they fail (never skip) when it is missing (SPEC 7.4)."""
    if not MODEL_PATH.is_file():
        pytest.fail(
            f"trained PPO model missing: {MODEL_PATH} does not exist. Train it with train_ppo.py (SPEC 7.3); "
            "P6-P8 fail rather than skip without it (SPEC 7.4)."
        )
    return MODEL_PATH


# --------------------------------------------------------------------------------------------------
# P1: Gymnasium API
# --------------------------------------------------------------------------------------------------

def test_P1_check_env():
    """P1: ``gymnasium.utils.env_checker.check_env`` passes (no errors) on the default environment."""
    from gymnasium.utils.env_checker import check_env

    check_env(_env())


def test_spaces_match_spec():
    """Supporting check of SPEC 7.1: observation is 25 float32 values, action is the box [-1, 1]^4."""
    from gymnasium import spaces

    env = _env()
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.observation_space.dtype == np.float32
    assert isinstance(env.action_space, spaces.Box)
    assert env.action_space.shape == (4,)
    np.testing.assert_array_equal(env.action_space.low, -np.ones(4))
    np.testing.assert_array_equal(env.action_space.high, np.ones(4))
    obs, info = env.reset(seed=0)
    assert np.asarray(obs).shape == (OBS_DIM,) and np.asarray(obs).dtype == np.float32
    assert isinstance(info, dict)


def test_observation_layout_on_reference():
    """Supporting check of the SPEC 7.1 observation layout: with ``perturb=False`` on a still reference the drone
    starts at rest, level, exactly on the reference, so e_p = e_v = a_ref = w = a_prev = 0 and R = I. Tolerance 1e-6
    (float32 storage of exact zeros and ones)."""
    env = _env()
    obs, _ = env.reset(seed=0, options=_still_options((0.0, 0.0, 1.0)))
    obs = np.asarray(obs, float)
    expected = np.zeros(OBS_DIM)
    expected[9:18] = np.eye(3).reshape(9)
    np.testing.assert_allclose(obs, expected, atol=1e-6, rtol=0,
                               err_msg="obs != [0 e_p, 0 e_v, 0 a_ref, I row-major, 0 w, 0 a_prev]")


# --------------------------------------------------------------------------------------------------
# P2: determinism
# --------------------------------------------------------------------------------------------------

def test_P2_seeded_determinism():
    """P2: two fresh environments reset with the same seed give the same initial observation and the same
    observations and rewards for the same 20-action sequence (exact)."""
    actions = np.random.default_rng(0).uniform(-1.0, 1.0, size=(20, 4)).astype(np.float32)
    runs = []
    for _ in range(2):
        env = _env()
        obs, _ = env.reset(seed=0)
        rec = {"obs": [np.array(obs)], "rew": [], "term": [], "trunc": []}
        for a in actions:
            obs, r, term, trunc, _ = env.step(a.copy())
            rec["obs"].append(np.array(obs)); rec["rew"].append(float(r))
            rec["term"].append(bool(term)); rec["trunc"].append(bool(trunc))
            if term or trunc:
                break
        runs.append(rec)
    a, b = runs
    assert np.array_equal(a["obs"][0], b["obs"][0]), "initial observations differ for the same seed"
    assert len(a["rew"]) == len(b["rew"]), "episodes ended at different steps"
    for k, (oa, ob) in enumerate(zip(a["obs"], b["obs"])):
        assert np.array_equal(oa, ob), f"observation {k} differs"
    assert a["rew"] == b["rew"], f"rewards differ: {a['rew']} vs {b['rew']}"
    assert a["term"] == b["term"] and a["trunc"] == b["trunc"]


def test_P2_seed_changes_mission():
    """Supporting check of SPEC 7.1 (random missions and perturbations): different seeds give different initial
    observations, so P2 is not passed by an environment that ignores the seed."""
    env = _env()
    o0, _ = env.reset(seed=0)
    o1, _ = env.reset(seed=1)
    assert not np.array_equal(np.asarray(o0), np.asarray(o1))


# --------------------------------------------------------------------------------------------------
# P3: action 0 is hover thrust with zero rate
# --------------------------------------------------------------------------------------------------

class _SpacesEnv:
    """Minimal Gymnasium env with the SPEC 7.1 spaces, only used to build a PPO model object."""

    def __new__(cls):
        import gymnasium as gym
        from gymnasium import spaces

        class _E(gym.Env):
            observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
            action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

            def reset(self, seed=None, options=None):
                super().reset(seed=seed)
                return np.zeros(OBS_DIM, np.float32), {}

            def step(self, action):
                return np.zeros(OBS_DIM, np.float32), 0.0, False, True, {}

        return _E()


def _zero_action_ppo():
    """A real SB3 PPO model whose deterministic action is exactly 0 for every observation (action head zeroed)."""
    import torch
    from stable_baselines3 import PPO

    model = PPO("MlpPolicy", _SpacesEnv(), seed=0, device="cpu")
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
    rng = np.random.default_rng(3)
    for _ in range(3):  # harness check
        a, _ = model.predict(rng.normal(size=OBS_DIM).astype(np.float32), deterministic=True)
        assert np.array_equal(np.asarray(a), np.zeros(4)), f"zeroed policy gave {a}"
    return model


@pytest.mark.parametrize("w0", [(0.0, 0.0, 0.0), (0.4, -0.3, 0.2)])
def test_P3_action_zero_controller(w0):
    """P3: action 0 maps to f = m g and w_cmd = 0 (1e-9, exact algebra).

    Through ``PPOController`` with a policy that always answers 0: at rest-rate w = 0 the moment must be 0; at
    w0 = (0.4, -0.3, 0.2) rad/s it must be the SPEC 7.1 rate law with w_cmd = 0, M = J k_w (0 - w) + w x J w,
    k_w = 20 1/s, so a non-zero w_cmd would show. Thrust mg is within the motor range, so not clipped."""
    from drone.controllers.ppo import PPOController
    from drone.model import build_model, params_from_model
    from drone.state import get_state, set_state

    model = build_model(scene="empty")
    params = params_from_model(model)
    data = mujoco.MjData(model)
    w0 = np.asarray(w0, float)
    set_state(model, data, (0.0, 0.0, 1.0), w=w0)
    s = get_state(model, data)
    ref = hover_mission((0.0, 0.0, 1.0)).sample(0.0)

    ctrl = PPOController(params, _zero_action_ppo())
    ctrl.reset()
    f, M = ctrl.compute(s, ref)
    w = np.asarray(s.w, float)
    J = np.asarray(params.J, float)
    M_expected = J @ (K_W * (np.zeros(3) - w)) + np.cross(w, J @ w)
    assert abs(float(f) - params.mass * params.g) < 1e-9, f"f = {float(f)!r}, m g = {params.mass * params.g!r}"
    np.testing.assert_allclose(np.asarray(M, float), M_expected, atol=1e-9, rtol=0)


def test_P3_action_zero_env_hover():
    """P3 in the environment: from rest, level and on a still reference at (0, 0, 1), one policy step (10 sim steps)
    of action 0 leaves the drone at rest. With f = m g and w_cmd = 0 the net force and moment are zero (no drag at
    rest), so e_p, e_v and w stay 0; a thrust error of 1e-9 N would move v by at most 1e-9 / m * 0.02 s < 1e-9 m/s.
    Bound 1e-9 on every one of e_p, e_v, w; R stays I to 1e-6 (float32 storage)."""
    env = _env()
    env.reset(seed=0, options=_still_options((0.0, 0.0, 1.0)))
    obs, _, term, trunc, _ = env.step(np.zeros(4, dtype=np.float32))
    obs = np.asarray(obs, float)
    assert not term and not trunc
    assert np.max(np.abs(obs[0:3])) < 1e-9, f"e_p = {obs[0:3]}"
    assert np.max(np.abs(obs[3:6])) < 1e-9, f"e_v = {obs[3:6]}"
    assert np.max(np.abs(obs[18:21])) < 1e-9, f"w = {obs[18:21]}"
    np.testing.assert_allclose(obs[9:18], np.eye(3).reshape(9), atol=1e-6, rtol=0)
    np.testing.assert_array_equal(obs[21:25], np.zeros(4), err_msg="previous action must be the 0 just applied")


# --------------------------------------------------------------------------------------------------
# P4, P5: reward on the reference and the crash penalty
# --------------------------------------------------------------------------------------------------

def test_P4_reward_on_reference():
    """P4: ``perturb=False`` on a still reference at (0, 0, 1), action 0 for one policy step: r = 1.0 within 1e-4
    (errors, action change and v_along are zero; only the alive bonus remains)."""
    env = _env()
    env.reset(seed=0, options=_still_options((0.0, 0.0, 1.0)))
    _, r, term, trunc, _ = env.step(np.zeros(4))
    assert not term and not trunc, "a hover step on the reference must not end the episode"
    assert abs(float(r) - 1.0) < 1e-4, f"reward on the reference {float(r)!r}, expected 1.0"


def test_P5_crash():
    """P5: start at rest on a still reference at (0, 0, 0.3) and apply a = (-1, 0, 0, 0) (minimum thrust 0.4 m g, so
    the drone sinks at 0.6 g): ``terminated`` within 1 s (50 policy steps), and that step's reward <= -49
    (crash penalty 50). The episode must not be truncated first (episode_s = 8 s)."""
    env = _env()
    env.reset(seed=0, options=_still_options((0.0, 0.0, 0.3)))
    a = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for k in range(50):
        _, r, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    assert term, f"not terminated after {k + 1} policy steps ({(k + 1) * POLICY_DT:.2f} s); truncated = {trunc}"
    assert float(r) <= -49.0, f"crash-step reward {float(r)!r} > -49"


# --------------------------------------------------------------------------------------------------
# P6-P8: the trained model
# --------------------------------------------------------------------------------------------------

def _episode(env, seed, act):
    """Run one episode from ``env.reset(seed=seed)``; return True for success (ended by truncation, not crash)."""
    obs, _ = env.reset(seed=seed)
    while True:
        obs, _, term, trunc, _ = env.step(act(obs))
        if term or trunc:
            return bool(trunc) and not bool(term)


def test_P6_learning_worked():
    """P6: on 10 random evaluation missions (seeds 1000-1009), the trained policy (deterministic) succeeds on at
    least 8, a uniform-random policy (action space seeded per mission) on at most 2. Success = the episode ends by
    truncation at episode_s, not by termination (crash)."""
    from stable_baselines3 import PPO

    model = PPO.load(str(_require_model()), device="cpu")
    env = _env()
    trained = [_episode(env, 1000 + i, lambda o: model.predict(o, deterministic=True)[0]) for i in range(10)]

    rand = []
    for i in range(10):
        env.action_space.seed(1000 + i)
        rand.append(_episode(env, 1000 + i, lambda o: env.action_space.sample()))
    assert sum(trained) >= 8, f"trained policy succeeded on {sum(trained)}/10 (per seed: {trained})"
    assert sum(rand) <= 2, f"random policy succeeded on {sum(rand)}/10 (per seed: {rand})"


P7_TARGET = np.array([0.0, 0.0, 1.0])
P7_P0 = (0.2, 0.1, 0.8)
P7_DURATION = 5.0


def test_P7_hover_hold():
    """P7: hover hold from (0.2, 0.1, 0.8) to (0, 0, 1) on the empty scene through ``drone.sim.run``: position error
    after 5 s < 5 cm (same bar as M6). Error at the last logged sample, within one sim step of t = 5 s."""
    from drone.controllers.ppo import PPOController
    from drone.model import build_model, params_from_model
    from drone.sim import run

    path = _require_model()
    model = build_model(scene="empty")
    params = params_from_model(model)
    mission = hover_mission(P7_TARGET, hold=P7_DURATION)
    log = run(PPOController(params, str(path)), mission, model=model, p0=P7_P0, duration=P7_DURATION)
    t, p = np.asarray(log.t), np.asarray(log.p)
    assert np.linalg.norm(p[0] - np.asarray(P7_P0)) < 1e-3
    assert t[-1] == pytest.approx(P7_DURATION, abs=0.0021)
    err = np.linalg.norm(p[-1] - P7_TARGET)
    assert err < 0.05, f"PPO: error after 5 s {err:.4f} m"


def test_P8_course():
    """P8: the held-out course with PPO: success, zero wall contacts, max error < 0.3 m, final error < 5 cm, max tilt
    < 45 deg (same bar as O10 and M7)."""
    from drone.controllers.ppo import PPOController
    from drone.model import build_model, params_from_model
    from drone.sim import metrics, run
    from drone.trajectory import course_mission

    path = _require_model()
    model = build_model(scene="course")
    params = params_from_model(model)
    mission = course_mission()
    log = run(PPOController(params, str(path)), mission, model=model)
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


# --------------------------------------------------------------------------------------------------
# P9, P10: reward v2, the heading term (SPEC 7.6)
# --------------------------------------------------------------------------------------------------

def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_P9_reset_option_sets_attitude():
    """Supporting check of the SPEC 7.6 reset option ``"R"``: with ``perturb=False`` the initial observation carries
    the given attitude (R row-major, observation entries 9-17) and the drone is otherwise on the reference.
    Tolerance 1e-6 (float32 storage)."""
    env = _env()
    R = _rot_z(90.0)
    obs, _ = env.reset(seed=0, options={**_still_options((0.0, 0.0, 1.0)), "R": R})
    obs = np.asarray(obs, float)
    np.testing.assert_allclose(obs[9:18], R.reshape(9), atol=1e-6, rtol=0, err_msg="initial R is not R_z(90 deg)")
    np.testing.assert_allclose(obs[0:9], np.zeros(9), atol=1e-6, rtol=0, err_msg="e_p, e_v, a_ref must be 0")
    np.testing.assert_allclose(obs[18:25], np.zeros(7), atol=1e-6, rtol=0, err_msg="w and a_prev must be 0")


def test_P9_heading_term():
    """P9: ``perturb=False`` on a still reference at (0, 0, 1) with initial attitude R = R_z(90 deg) (level, yawed
    90 deg), action 0 for one policy step: r = 1 - w_psi = 0.5 within 1e-3 (cos 90 deg = 0; every other term is zero
    and the rate loop holds w = 0, so psi barely moves). P4 (r = 1.0 at R = I) is the unchanged test above."""
    env = _env()
    env.reset(seed=0, options={**_still_options((0.0, 0.0, 1.0)), "R": _rot_z(90.0)})
    _, r, term, trunc, _ = env.step(np.zeros(4, dtype=np.float32))
    assert not term and not trunc, "a hover step on the reference must not end the episode"
    assert abs(float(r) - (1.0 - W_PSI)) < 1e-3, f"reward yawed 90 deg {float(r)!r}, expected {1.0 - W_PSI}"


def _require_path(path):
    """P10 needs each final model; missing -> fail, never skip (as P6-P8, SPEC 7.4)."""
    if not path.is_file():
        pytest.fail(f"trained PPO model missing: {path} does not exist (SPEC 7.6 / 8.4). P10 fails rather than "
                    "skips without it (as P6-P8, SPEC 7.4).")
    return path


@pytest.mark.parametrize("path, history", [(MODEL_PATH, 1), (MANY_PATH, 1), (MEMORY_PATH, 25)],
                         ids=["one_drone", "many_drones", "memory"])
def test_P10_course_heading(path, history):
    """P10: each final policy on the held-out nominal course: max |psi| over the run < 15 deg, with
    psi = atan2(R[1, 0], R[0, 0]) read from ``get_state`` after every simulation step."""
    from drone.controllers.ppo import PPOController
    from drone.model import build_model, params_from_model
    from drone.sim import run
    from drone.state import get_state
    from drone.trajectory import course_mission

    _require_path(path)
    model = build_model(scene="course")
    params = params_from_model(model)
    ctrl = PPOController(params, str(path)) if history == 1 else PPOController(params, str(path), history=history)
    psi = []

    def cb(m, d):
        R = np.asarray(get_state(m, d).R, float)
        psi.append(np.arctan2(R[1, 0], R[0, 0]))

    mission = course_mission()
    log = run(ctrl, mission, model=model, callback=cb)
    assert np.asarray(log.t)[-1] >= mission.total_time - 0.0021, "run must cover the whole mission"
    assert len(psi) > 0, "callback was never called"
    max_psi = float(np.degrees(np.max(np.abs(psi))))
    assert max_psi < 15.0, f"{path.name}: max |heading| on the course {max_psi:.2f} deg (bar 15 deg)"
