"""Gymnasium environment for training a PPO drone policy in MuJoCo (SPEC section 7.1).

The observation and action mappings here are shared with drone.controllers.ppo.PPOController, so the controller
flies exactly the interface the policy was trained on.
"""
import gymnasium as gym
import mujoco
import numpy as np

from .mixer import thrusts_from_wrench
from .model import BODY, build_model, params_from_model
from .state import get_state, set_state
from .trajectory import Mission

POLICY_DT = 0.02          # one action every 20 ms (50 Hz)
K_RATE = 20.0             # body-rate loop gain [1/s], same as MPPI
RATE_SCALE = np.array([3.0, 3.0, 1.5])   # rad/s at |action| = 1
THRUST_SCALE = 0.6        # f = m g (1 + 0.6 a0)
W_PATH, W_VEL, W_SMOOTH, W_SPEED, ALIVE, CRASH = 1.0, 0.1, 0.05, 0.1, 1.0, 50.0
OBS_DIM = 25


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


def _random_rotation(rng, max_angle):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = rng.uniform(0, max_angle)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class DroneTrackEnv(gym.Env):
    """Track a minimum-jerk reference with collective thrust and body-rate actions (SPEC 7.1)."""

    metadata = {"render_modes": []}

    def __init__(self, scene="empty", episode_s=8.0):
        super().__init__()
        self.model = build_model(scene)
        self.params = params_from_model(self.model)
        self.data = mujoco.MjData(self.model)
        self.episode_s = episode_s
        self.n_sub = int(round(POLICY_DT / self.model.opt.timestep))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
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
            target = rng.uniform([-1.0, -1.0, 0.6], [5.0, 1.0, 1.8])
            # keep peak speed (1.875 d / T for minimum jerk) at or below 2.5 m/s
            T = max(rng.uniform(1.5, 4.0), 1.875 * np.linalg.norm(target - prev) / 2.5)
            segments += [(target, T), (target, rng.uniform(0.0, 1.5))]
            prev = target
        return Mission(segments)

    # -- gym API --------------------------------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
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
            set_state(self.model, self.data, p0)
        self.t0 = self.data.time
        self.prev_action = np.zeros(4)
        state = get_state(self.model, self.data)
        return build_obs(state, ref0, self.prev_action), {}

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
        for _ in range(self.n_sub):
            mujoco.mj_step1(m, d)  # fresh kinematics before reading the state (stage 1 review B1)
            s = get_state(m, d)
            d.ctrl[:] = thrusts_from_wrench(self.params, f, rate_loop_moment(self.params, w_cmd, s.w))
            mujoco.mj_step2(m, d)
        mujoco.mj_forward(m, d)
        t = d.time - self.t0
        s = get_state(m, d)
        ref = self.mission.sample(t)
        e_p, e_v = s.p - ref.p, s.v - ref.v
        reward = (ALIVE - W_PATH * np.linalg.norm(e_p) - W_VEL * np.linalg.norm(e_v)
                  - W_SMOOTH * float(np.sum((a - self.prev_action) ** 2)) + W_SPEED * speed_along_path(s.v, ref.v))
        crashed = self._ground_contact() or s.R[2, 2] < 0.0 or np.linalg.norm(e_p) > 1.0
        if crashed:
            reward -= CRASH
        self.prev_action = a
        truncated = (not crashed) and t >= self.episode_s - 1e-9
        return build_obs(s, ref, a), float(reward), bool(crashed), bool(truncated), {"t": t, "crashed": crashed}
