"""Reference trajectories: minimum-jerk moves between hover points, and the standard course (SPEC section 3)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Ref:
    """Reference at one instant: position p [m], velocity v [m/s], acceleration a [m/s^2], yaw [rad]."""

    p: np.ndarray
    v: np.ndarray
    a: np.ndarray
    yaw: float = 0.0


class MinJerk:
    """Quintic move from p0 to p1 in `duration` seconds with zero velocity and acceleration at both ends."""

    def __init__(self, p0, p1, duration):
        self.p0, self.p1, self.T = np.asarray(p0, float), np.asarray(p1, float), float(duration)

    def sample(self, t):
        d = self.p1 - self.p0
        if self.T <= 0 or t >= self.T:
            return self.p1.copy(), np.zeros(3), np.zeros(3)
        if t <= 0:
            return self.p0.copy(), np.zeros(3), np.zeros(3)
        s = t / self.T
        pos = 10 * s**3 - 15 * s**4 + 6 * s**5
        vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / self.T
        acc = (60 * s - 180 * s**2 + 120 * s**3) / self.T**2
        return self.p0 + d * pos, d * vel, d * acc


class Mission:
    """A sequence of segments (target_xyz, duration).

    The first segment holds at its target for its duration; each later segment moves from the previous
    target to its own target in its duration (a hold is a segment that repeats the previous target).
    """

    def __init__(self, segments, phases=None, yaw=0.0):
        self.targets = [np.asarray(s[0], float) for s in segments]
        self.durations = [float(s[1]) for s in segments]
        self.phases = phases or [f"segment{i}" for i in range(len(segments))]
        self.yaw = yaw
        self.moves = [MinJerk(self.targets[0], self.targets[0], self.durations[0])]
        for i in range(1, len(segments)):
            self.moves.append(MinJerk(self.targets[i - 1], self.targets[i], self.durations[i]))
        self.starts = np.concatenate([[0.0], np.cumsum(self.durations)])
        self.total_time = float(self.starts[-1])

    def _index(self, t):
        i = int(np.searchsorted(self.starts, t, side="right") - 1)
        return min(max(i, 0), len(self.moves) - 1)

    def sample(self, t):
        i = self._index(t)
        p, v, a = self.moves[i].sample(t - self.starts[i])
        return Ref(p=p, v=v, a=a, yaw=self.yaw)

    def phase(self, t):
        return self.phases[self._index(t)]


def course_mission():
    """The standard course: up to 1.5 m, down to 1.2 m, through the opening at x = 3.6 m, then hold."""
    segments = [((0, 0, 0.3), 1.0), ((0, 0, 1.5), 3.0), ((0, 0, 1.5), 1.0), ((0, 0, 1.2), 2.0),
                ((0, 0, 1.2), 1.0), ((5.0, 0, 1.2), 6.0), ((5.0, 0, 1.2), 3.0)]
    phases = ["start", "up", "up", "down", "down", "through", "hold"]
    return Mission(segments, phases)


class CourseB:
    """Course B (SPEC 10.1, 10.7): take off to 1.2 m, cruise along x at speed V through walls at x = 4, 8, 12 m,
    stop at x = 15 m and hold. The ramps are minimum-jerk velocity blends lasting T_r = min(2, 4/V) s."""

    wall_x = (4.0, 8.0, 12.0)
    LENGTH = 15.0

    def __init__(self, V):
        self.V = float(V)
        self.yaw = 0.0
        self.Tr = min(2.0, 4.0 / self.V)
        self.lift = Mission([((0, 0, 0.3), 1.0), ((0, 0, 1.2), 2.0), ((0, 0, 1.2), 1.0)],
                            ["start", "up", "settle"])
        self.t_go = self.lift.total_time                          # 4 s
        self.d_ramp = self.V * self.Tr / 2.0
        self.T_cruise = (self.LENGTH - 2 * self.d_ramp) / self.V
        self.t_cruise = self.t_go + self.Tr
        self.t_down = self.t_cruise + self.T_cruise
        self.t_stop = self.t_down + self.Tr
        self.total_time = self.t_stop + 2.0

    def _ramp(self, tau):
        """Distance (in units of V*T_r), speed fraction and acceleration factor of the ramp-up at tau in [0, 1]."""
        x = 2.5 * tau**4 - 3 * tau**5 + tau**6            # integral of the blend 10t^3 - 15t^4 + 6t^5
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
        return x, s, ds

    def _x(self, t):
        V, Tr = self.V, self.Tr
        if t <= self.t_go:
            return 0.0, 0.0, 0.0
        if t < self.t_cruise:
            x, s, ds = self._ramp((t - self.t_go) / Tr)
            return V * Tr * x, V * s, V / Tr * ds
        if t < self.t_down:
            return self.d_ramp + V * (t - self.t_cruise), V, 0.0
        if t < self.t_stop:
            x, s, ds = self._ramp((self.t_stop - t) / Tr)       # mirror of the ramp-up
            return self.LENGTH - V * Tr * x, V * s, -V / Tr * ds
        return self.LENGTH, 0.0, 0.0

    def sample(self, t):
        if t <= self.t_go:
            return self.lift.sample(t)
        x, v, a = self._x(t)
        return Ref(p=np.array([x, 0.0, 1.2]), v=np.array([v, 0.0, 0.0]), a=np.array([a, 0.0, 0.0]), yaw=0.0)

    def phase(self, t):
        if t <= self.t_go:
            return self.lift.phase(t)
        for name, end in (("ramp_up", self.t_cruise), ("cruise", self.t_down), ("ramp_down", self.t_stop)):
            if t < end:
                return name
        return "hold"


def course_b_mission(V):
    """Course B at cruise speed V [m/s] (SPEC 10.1)."""
    return CourseB(V)
