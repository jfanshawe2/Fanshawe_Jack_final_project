"""Faults that make the true drone differ from the one every controller believes in (SPEC section 8.2)."""
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from .model import BODY, MOTORS

FAULT_NAMES = ("payload", "motor_loss", "motor_lag", "sensor_delay", "wind")
GUST_TAU = 1.0  # s, correlation time of the gust process


@dataclass(frozen=True)
class Faults:
    """All zero = the nominal drone.

    payload: extra mass as a fraction of nominal. motor_loss: fraction of thrust lost by motor 1.
    motor_lag: first-order time constant [s] on every motor. sensor_delay: [s] delay on what the controller sees.
    wind: mean crosswind [m/s] along wind_dir * y, with gusts of standard deviation gust * wind.
    """

    payload: float = 0.0
    motor_loss: float = 0.0
    motor_lag: float = 0.0
    sensor_delay: float = 0.0
    wind: float = 0.0
    wind_dir: float = 1.0
    gust: float = 0.3

    def any(self):
        return any(getattr(self, n) != 0.0 for n in FAULT_NAMES)


def capture_nominal(model):
    """Copy the model values that static faults change, so they can be re-applied from nominal."""
    bid = model.body(BODY).id
    return {"mass": float(model.body_mass[bid]), "inertia": model.body_inertia[bid].copy(),
            "gear": {m: model.actuator(m).gear.copy() for m in MOTORS}, "wind": model.opt.wind.copy()}


def apply_static(model, data, faults, nominal):
    """Set mass, inertia and motor gear from `nominal` scaled by the faults (in place), then refresh constants."""
    bid = model.body(BODY).id
    model.body_mass[bid] = nominal["mass"] * (1.0 + faults.payload)
    model.body_inertia[bid] = nominal["inertia"] * (1.0 + faults.payload)
    for i, m in enumerate(MOTORS):
        scale = (1.0 - faults.motor_loss) if i == 0 else 1.0
        model.actuator(m).gear[:] = nominal["gear"][m] * scale
    model.opt.wind[:] = nominal["wind"]
    mujoco.mj_setConst(model, data)


class FaultRuntime:
    """Per-step faults: motor lag, sensor delay buffer, and the seeded gust process."""

    def __init__(self, model, faults, seed=0):
        self.f = faults
        self.dt = model.opt.timestep
        self.delay_steps = int(round(faults.sensor_delay / self.dt))
        self.buffer = deque(maxlen=self.delay_steps + 1)
        self.T = None
        self.rng = np.random.default_rng(seed)
        self.gust = np.zeros(3)

    def observe(self, state):
        """Record the true state and return what the controller sees (the state from delay_steps ago)."""
        if not self.buffer:
            self.buffer.extend([state] * (self.delay_steps + 1))
        else:
            self.buffer.append(state)
        return self.buffer[0]

    def motors(self, T_cmd):
        """Applied thrusts after the first-order lag (the applied thrust starts at the first command)."""
        T_cmd = np.asarray(T_cmd, float)
        if self.f.motor_lag <= 0.0:
            return T_cmd
        if self.T is None:
            self.T = T_cmd.copy()
        else:
            # exact discretisation of the first-order lag: stable for any tau (forward Euler, dt/tau, blew up for
            # tau < dt/2 during "many drones" training; DEV_LOG F5)
            self.T = self.T + (T_cmd - self.T) * (1.0 - np.exp(-self.dt / self.f.motor_lag))
        return self.T.copy()

    def wind(self, model):
        """Advance the gust process and set the model's wind vector [m/s]."""
        if self.f.wind <= 0.0:
            return
        sigma = self.f.gust * self.f.wind
        a = self.dt / GUST_TAU
        self.gust = self.gust * (1 - a) + sigma * np.sqrt(2 * a) * self.rng.standard_normal(3)
        model.opt.wind[:] = np.array([0.0, self.f.wind_dir * self.f.wind, 0.0]) + self.gust
