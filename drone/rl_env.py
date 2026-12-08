"""Gymnasium environment for training a PPO drone policy in MuJoCo (SPEC section 7.1).

The observation and action mappings here are shared with drone.controllers.ppo.PPOController, so the controller
flies exactly the interface the policy was trained on.
"""
from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from .faults import FaultRuntime, Faults, apply_static, capture_nominal
from .mixer import thrusts_from_wrench
from .model import BODY, build_model, params_from_model
from .state import get_state, set_state
from .trajectory import Mission

POLICY_DT = 0.02          # one action every 20 ms (50 Hz)
K_RATE = 20.0             # body-rate loop gain [1/s], same as MPPI
RATE_SCALE = np.array([3.0, 3.0, 1.5])   # rad/s at |action| = 1
THRUST_SCALE = 0.6        # f = m g (1 + 0.6 a0)
W_PATH, W_VEL, W_SMOOTH, W_SPEED, ALIVE, CRASH = 1.0, 0.1, 0.05, 0.1, 1.0, 50.0
W_YAW = 0.5              # reward v2 heading term (SPEC 7.6): the v1 policies flew the course yawed ~40 deg
OBS_DIM = 25
# "many drones" training ranges: about half the tested sweep range (SPEC 8.4)
DR_RANGES = {"payload": 0.5, "motor_loss": 0.3, "motor_lag": 0.06, "sensor_delay": 0.04, "wind": 3.0}


class ObsHistory:
    """Stack the last `n` single-step observations, oldest first, zero-padded at the start (SPEC 8.4)."""

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.buf = deque([np.zeros(OBS_DIM, np.float32)] * self.n, maxlen=self.n)

    def __call__(self, obs):
        if self.n == 1:
            return obs
        self.buf.append(obs)
        return np.concatenate(list(self.buf)).astype(np.float32)


def action_to_command(params, a):
    """Action in [-1, 1]^4 -> (total thrust f [N], commanded body rate (3,) [rad/s])."""
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    f = params.mass * params.g * (1.0 + THRUST_SCALE * a[0])
    return float(np.clip(f, 0.0, 4 * params.t_max)), RATE_SCALE * a[1:4]


def rate_loop_moment(params, w_cmd, w):
    """Body-rate loop: M = J k (w_cmd - w) + w x J w (same as MPPI's)."""
    J = params.J
    return J @ (K_RATE * (np.asarray(w_cmd) - w)) + np.cross(w, J @ w)


def build_obs(state, ref, prev_action):
    """25-value observation: position error, velocity error, reference acceleration, R (row-major), body rate,
    previous action."""
    return np.concatenate([state.p - ref.p, state.v - ref.v, np.asarray(ref.a, float), state.R.reshape(9),
                           state.w, np.asarray(prev_action, float)]).astype(np.float32)


def speed_along_path(v, v_ref):
    """Speed along the reference direction, capped at the reference speed; zero when the reference is still."""
    s = float(np.linalg.norm(v_ref))
    if s < 1e-3:
        return 0.0
    return min(float(v @ (v_ref / s)), s)


def heading(R):
    """Heading [rad] of the body x-axis in the world x-y plane: atan2(R10, R00)."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def heading_penalty(R, yaw_ref=0.0, w=W_YAW):
    """Reward v2 heading term w_psi (1 - cos(psi - psi_ref)), in [0, 2 w_psi] (SPEC 7.6)."""
    return w * (1.0 - np.cos(heading(R) - yaw_ref))


def _random_rotation(rng, max_angle):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = rng.uniform(0, max_angle)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class DroneTrackEnv(gym.Env):
    """Track a minimum-jerk reference with collective thrust and body-rate actions (SPEC 7.1)."""

    metadata = {"render_modes": []}

    def __init__(self, scene="empty", episode_s=8.0, randomize=False, history=1, yaw_weight=W_YAW, max_speed=2.5):
        super().__init__()
        self.model = build_model(scene)
        self.params = params_from_model(self.model)  # nominal: the policy's actions are mapped with these
        self.data = mujoco.MjData(self.model)
        self.nominal = capture_nominal(self.model)
        self.randomize, self.history = randomize, ObsHistory(history)
        self.max_speed = max_speed  # 5.0 for the fast policies of stage 6 (SPEC 10.6); 2.5 keeps the old missions
        self.yaw_weight = yaw_weight  # w_psi; 1.0 only for many-drones attempt 4 (SPEC 7.6, DEV_LOG F10)
        self.episode_s = episode_s
        self.n_sub = int(round(POLICY_DT / self.model.opt.timestep))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM * history,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        bid = self.model.body(BODY).id
        self._drone_geoms = set(np.flatnonzero(self.model.geom_bodyid == bid).tolist())
        self._floor = {i for i in range(self.model.ngeom) if self.model.geom(i).name == "floor"}

    # -- missions -------------------------------------------------------------------------------------------------
    def _random_mission(self):
        rng = self.np_random
        start = np.array([0.0, 0.0, 1.0]) + rng.uniform([-0.3, -0.3, -0.2], [0.3, 0.3, 0.2])
        segments, prev = [(start, rng.uniform(0.0, 1.0))], start
        for _ in range(int(rng.integers(2, 4))):
            fast = self.max_speed > 2.5
            target = rng.uniform([-1.0, -1.0, 0.6], [8.0 if fast else 5.0, 1.0, 1.8])
            # keep peak speed (1.875 d / T for minimum jerk) at or below 2.5 m/s
            T = max(rng.uniform(1.0 if fast else 1.5, 4.0), 1.875 * np.linalg.norm(target - prev) / self.max_speed)
            segments += [(target, T), (target, rng.uniform(0.0, 1.5))]
            prev = target
        return Mission(segments)

    # -- gym API --------------------------------------------------------------------------------------------------
    def _sample_faults(self):
        rng = self.np_random
        on = {k: (rng.uniform(0, hi) if rng.random() < 0.5 else 0.0) for k, hi in DR_RANGES.items()}
        return Faults(**on, wind_dir=float(rng.choice([-1.0, 1.0])))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "faults" in options:
            self.faults = options["faults"]
        else:
            self.faults = self._sample_faults() if self.randomize else Faults()
        mujoco.mj_resetData(self.model, self.data)
        apply_static(self.model, self.data, self.faults, self.nominal)
        mujoco.mj_resetData(self.model, self.data)
        self.rt = FaultRuntime(self.model, self.faults, int(self.np_random.integers(2**31)))
        if "mission" in options:
            self.mission = options["mission"]
            perturb = options.get("perturb", False)
        else:
            self.mission = self._random_mission()
            perturb = options.get("perturb", True)
        ref0 = self.mission.sample(0.0)
        p0 = np.asarray(options.get("p0", ref0.p), float)
        if perturb:
            rng = self.np_random
            set_state(self.model, self.data, p0 + rng.uniform(-0.2, 0.2, 3), v=rng.uniform(-0.2, 0.2, 3),
                      R=_random_rotation(rng, np.radians(10)), w=rng.uniform(-0.3, 0.3, 3))
        else:
            set_state(self.model, self.data, p0, R=np.asarray(options.get("R", np.eye(3)), float))
        self.t0 = self.data.time
        self.prev_action = np.zeros(4)
        self.history.reset()
        # what the policy sees (possibly delayed); reused by the first sub-step so each step observes once
        self.seen = self.rt.observe(get_state(self.model, self.data))
        return self.history(build_obs(self.seen, ref0, self.prev_action)), {}

    def _ground_contact(self):
        for c in self.data.contact[:self.data.ncon]:
            if (c.geom1 in self._drone_geoms and c.geom2 in self._floor) or \
               (c.geom2 in self._drone_geoms and c.geom1 in self._floor):
                return True
        return False

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        f, w_cmd = action_to_command(self.params, a)
        m, d = self.model, self.data
        for j in range(self.n_sub):
            mujoco.mj_step1(m, d)  # fresh kinematics before reading the state (stage 1 review B1)
            seen = self.seen if j == 0 else self.rt.observe(get_state(m, d))
            T = thrusts_from_wrench(self.params, f, rate_loop_moment(self.params, w_cmd, seen.w))
            d.ctrl[:] = self.rt.motors(T)
            self.rt.wind(m)
            mujoco.mj_step2(m, d)
        mujoco.mj_forward(m, d)
        t = d.time - self.t0
        s = get_state(m, d)  # the true state, for the reward and the crash check
        self.seen = self.rt.observe(s)
        ref = self.mission.sample(t)
        e_p, e_v = s.p - ref.p, s.v - ref.v
        reward = (ALIVE - W_PATH * np.linalg.norm(e_p) - W_VEL * np.linalg.norm(e_v)
                  - W_SMOOTH * float(np.sum((a - self.prev_action) ** 2)) + W_SPEED * speed_along_path(s.v, ref.v)
                  - heading_penalty(s.R, ref.yaw, self.yaw_weight))
        crashed = self._ground_contact() or s.R[2, 2] < 0.0 or np.linalg.norm(e_p) > 1.0
        if crashed:
            reward -= CRASH
        self.prev_action = a
        truncated = (not crashed) and t >= self.episode_s - 1e-9
        obs = self.history(build_obs(self.seen, ref, a))
        return obs, float(reward), bool(crashed), bool(truncated), {"t": t, "crashed": crashed}
