"""PPO controller: a trained policy flying through the same thrust/body-rate interface as in training (SPEC 7.2)."""
import numpy as np

from ..rl_env import POLICY_DT, ObsHistory, action_to_command, build_obs, rate_loop_moment


class PPOController:
    """Queries the trained policy every 0.02 s (deterministic), holds the action, and runs the 500 Hz rate loop."""

    def __init__(self, params, model, sim_dt=0.002, history=1):
        if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
            from stable_baselines3 import PPO
            model = PPO.load(str(model), device="cpu")
        self.p, self.model = params, model
        self.every = int(round(POLICY_DT / sim_dt))
        self.history = ObsHistory(history)
        self.reset()

    def reset(self):
        """Start a new flight: no held action, previous action zero (drone.sim.run calls this)."""
        self.n = 0
        self.action = np.zeros(4)
        self.prev_action = np.zeros(4)
        self.history.reset()

    def compute(self, state, ref):
        if self.n % self.every == 0:
            obs = self.history(build_obs(state, ref, self.prev_action))
            act, _ = self.model.predict(obs, deterministic=True)
            self.action = np.clip(np.asarray(act, float), -1.0, 1.0)
            self.prev_action = self.action
        self.n += 1
        f, w_cmd = action_to_command(self.p, self.action)
        return f, rate_loop_moment(self.p, w_cmd, state.w)
