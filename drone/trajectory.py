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
