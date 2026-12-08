"""Stage 5: a hidden opening, a stereo sensor that sees it only within range, and a shared re-planner (SPEC 9).

Numbers (focal length, baseline, frame rate, weather levels) come from docs/weather_sensing_research.md.
"""
import bisect
from dataclasses import dataclass

import numpy as np

from .trajectory import Ref

WALL_X = 3.6          # m, wall plane
HALF = 0.4            # m, opening half-size (0.8 m square)
NOMINAL_Z = 1.2       # m, opening centre height the planner assumes before it sees anything
WALL_TOP = 2.4        # m, top of the wall
WALL_HALF_WIDTH = 1.4  # m, half-width of the top and bottom boxes (as in the scene file)
SIDE_HALF_WIDTH = 0.5  # m, half-width of the left and right boxes
F_PX = 337.0          # px, RealSense D435 focal length at 640x480
BASELINE = 0.05       # m, RealSense D435 stereo baseline
FRAME_STEPS = 17      # simulation steps per camera frame (30 Hz at dt = 2 ms -> 34 ms)
CLEARANCE = 0.35      # m, the re-planned offset must be reached this far before the estimated wall (half-span + margin)
MIN_REPLAN_S = 0.15   # s, shortest allowed re-plan
REPLAN_TOL = 0.01     # m, estimate changes up to this do not trigger a re-plan (v2; was 1 mm, DEV_LOG F12)
REPLAN_GAP = 0.1      # s, minimum time between re-plans (v2)
COMMIT_S = 0.3        # s, no re-plan with less than this left before the current deadline (v2)
A_MAX = 5.0           # m/s^2, re-plan feasibility limit (about 27 deg of tilt) (v2)
MINJERK_PEAK = 10.0 / np.sqrt(3.0)  # peak acceleration of a rest-to-rest minimum-jerk move = this * distance / T^2
CLAMP = np.array([1.0, 0.6])        # m, |o_y|, |o_z| limits: wall extent minus the opening half-size (v2)
GATE_CHI2 = 14.16     # chi-square, 3 dof, 99.73% (the 3-sigma equivalent) (v2)
GATE_RESET = 3        # consecutive gate rejections that re-initialise the filter (v2)


@dataclass(frozen=True)
class Opening:
    """Centre of a 0.8 m square opening: lateral y [m], height z [m], wall x [m] (3.6 for the stage 1 course)."""

    y: float = 0.0
    z: float = NOMINAL_Z
    x: float = WALL_X

    @property
    def centre(self):
        return np.array([self.x, self.y, self.z])


def sample_opening(seed):
    """Draw the hidden opening for run `seed`: y ~ U(-0.5, 0.5), z = 1.2 + U(-0.2, 0.2) (SPEC 9.1)."""
    rng = np.random.default_rng(seed)
    y = float(rng.uniform(-0.5, 0.5))
    z = NOMINAL_Z + float(rng.uniform(-0.2, 0.2))
    return Opening(y, z)


COURSE_B_WALLS = (4.0, 8.0, 12.0)


def sample_openings(seed, walls=COURSE_B_WALLS):
    """Draw one hidden opening per wall for run `seed`: y1, z1, y2, z2, ... (SPEC 10.1, 10.7)."""
    rng = np.random.default_rng(seed)
    out = []
    for x in walls:
        y = float(rng.uniform(-0.5, 0.5))
        z = NOMINAL_Z + float(rng.uniform(-0.2, 0.2))
        out.append(Opening(y, z, float(x)))
    return tuple(out)


def _set_box(model, name, pos, size):
    gid = model.geom(name).id
    model.geom_pos[gid] = pos
    model.geom_size[gid] = size
    model.geom_rbound[gid] = float(np.linalg.norm(size))  # MuJoCo's bounding sphere for a box
    model.geom_aabb[gid] = [0.0, 0.0, 0.0, *size]


def _move_wall(model, prefix, opening):
    """Move one wall's four boxes (geoms `{prefix}bottom` etc.) so its opening is centred at opening.centre."""
    x, y, z = opening.x, opening.y, opening.z
    t = 0.06  # half-thickness, unchanged
    hb = (z - HALF) / 2.0
    ht = (WALL_TOP - (z + HALF)) / 2.0
    _set_box(model, prefix + "bottom", [x, y, hb], [t, WALL_HALF_WIDTH, hb])
    _set_box(model, prefix + "top", [x, y, z + HALF + ht], [t, WALL_HALF_WIDTH, ht])
    _set_box(model, prefix + "left", [x, y + HALF + SIDE_HALF_WIDTH, z], [t, SIDE_HALF_WIDTH, HALF])
    _set_box(model, prefix + "right", [x, y - HALF - SIDE_HALF_WIDTH, z], [t, SIDE_HALF_WIDTH, HALF])


def place_opening(model, opening):
    """Move the four wall boxes of a course-scene model (in place) so the opening is centred at (3.6, y, z)."""
    _move_wall(model, "wall_", Opening(opening.y, opening.z, WALL_X))
    _refit_world_bvh(model)


def place_openings(model, openings):
    """Course B: move wall i's boxes (`wall{i}_*`, i = 1, 2, 3) to opening i, then refit the BVH once (SPEC 10.2)."""
    for i, op in enumerate(openings, 1):
        _move_wall(model, f"wall{i}_", op)
    _refit_world_bvh(model)


def _refit_world_bvh(model):
    """Recompute the world body's bounding-volume tree after moving its boxes.

    MuJoCo precomputes this tree at compile time and uses it to decide which geom pairs to test, so without the refit
    the drone would collide with the walls where they used to be (DEV_LOG F11). Leaves of the world body are in the
    world frame; a box leaf is (pos, size) because the wall boxes are axis-aligned.
    """
    def fit(node):
        left, right = model.bvh_child[node]
        gid = model.bvh_nodeid[node]
        if left < 0 and right < 0:
            if gid >= 0 and (model.geom(gid).name or "").startswith("wall"):
                model.bvh_aabb[node] = [*model.geom_pos[gid], *model.geom_size[gid]]
            return model.bvh_aabb[node]
        boxes = [fit(c) for c in (left, right) if c >= 0]
        lo = np.min([bx[:3] - bx[3:] for bx in boxes], axis=0)
        hi = np.max([bx[:3] + bx[3:] for bx in boxes], axis=0)
        model.bvh_aabb[node] = [*((lo + hi) / 2), *((hi - lo) / 2)]
        return model.bvh_aabb[node]

    fit(model.body_bvhadr[0])


@dataclass(frozen=True)
class SensorSpec:
    """Preview distance D [m], disparity noise sigma_d [px], frame dropout probability, latency [s] (SPEC 9.3)."""

    D: float
    sigma_d: float = 0.0
    p_drop: float = 0.0
    latency: float = 0.0


def perfect(D):
    """A sensor that sees exactly, instantly, within D metres."""
    return SensorSpec(float(D))


WEATHER = {
    "clear": SensorSpec(8.0, 0.1, 0.0, 0.040),
    "rain": SensorSpec(6.0, 0.3, 0.10, 0.050),
    "fog": SensorSpec(6.0, 0.3, 0.05, 0.040),
    "dense_fog": SensorSpec(4.0, 0.5, 0.15, 0.050),
    "smoke": SensorSpec(2.5, 1.0, 0.30, 0.060),
    "night_lit": SensorSpec(3.0, 1.0, 0.20, 0.070),
}


def backproject(u, v, d):
    """Pixel coordinates u, v and disparity d [px] -> relative position (x, y, z) [m]."""
    x = F_PX * BASELINE / d
    return np.array([x, u * x / F_PX, v * x / F_PX])


def frame_covariance(u, v, d, sigma_d):
    """Covariance of one back-projected frame, sigma_d^2 J J^T at the measured (u, v, d) (SPEC 9.10)."""
    b = BASELINE
    J = np.array([[0.0, 0.0, -F_PX * b / d**2],
                  [b / d, 0.0, -u * b / d**2],
                  [0.0, b / d, -v * b / d**2]])
    return sigma_d**2 * J @ J.T


class StereoSensor:
    """Forward stereo camera on the drone (looks along world +x; attitude and field of view ignored, SPEC 9.2)."""

    def __init__(self, spec, opening, seed=0, dt=0.002):
        self.spec, self.opening = spec, opening
        self.rng = np.random.default_rng(seed)
        self.delay_steps = int(round(spec.latency / dt))
        self.pending = []           # (arrival step, world measurement (3,), covariance (3, 3) or None)
        self.info = None            # information matrix Lambda = P^-1
        self.eta = None             # information vector
        self.estimate = None
        self.P = None               # estimate covariance
        self.n_frames = 0
        self.n_dropped = 0
        self.n_rejected = 0
        self._streak = 0            # consecutive outlier-gate rejections

    def _pixels(self, rel):
        """Noisy (u, v, d) [px] of relative position `rel` (dx > 0)."""
        dx, dy, dz = (float(r) for r in rel)
        u, v, d = F_PX * dy / dx, F_PX * dz / dx, F_PX * BASELINE / dx
        s = self.spec.sigma_d
        if s > 0.0:
            n = self.rng.standard_normal(3)
            u, v, d = u + s * n[0], v + s * n[1], d + s * n[2]
        return u, v, d

    def measure(self, rel):
        """One noisy back-projected measurement of relative position `rel` (dx > 0), or None if disparity <= 0."""
        u, v, d = self._pixels(rel)
        return None if d <= 0.0 else backproject(u, v, d)

    def step(self, k, p):
        """Advance one simulation step (index k, true drone position p). Returns True if the estimate changed."""
        rel = self.opening.centre - np.asarray(p, float)
        if k % FRAME_STEPS == 0 and 0.0 < rel[0] <= self.spec.D:
            self.n_frames += 1
            if self.spec.p_drop > 0.0 and self.rng.random() < self.spec.p_drop:
                self.n_dropped += 1
            else:
                m = self.measure(rel)  # every frame goes through measure (tests may substitute it)
                if m is not None:
                    u, v, d = F_PX * m[1] / m[0], F_PX * m[2] / m[0], F_PX * BASELINE / m[0]  # measured pixels
                    cov = frame_covariance(u, v, d, self.spec.sigma_d) if self.spec.sigma_d > 0.0 else None
                    self.pending.append((k + self.delay_steps, np.asarray(p, float) + m, m[0], cov))
        changed = False
        while self.pending and self.pending[0][0] <= k:
            _, x, depth, cov = self.pending.pop(0)
            changed |= self._fuse(x, depth, cov)
        return changed

    def _fuse(self, x, depth, cov):
        """Add one world-frame frame to the estimate (SPEC 9.10). Returns True if the estimate changed."""
        if cov is None:  # perfect sensor: exact frames, the latest is the truth
            changed = self.estimate is None or not np.array_equal(x, self.estimate)
            self.estimate = x
            return changed
        if depth > self.spec.D:  # range gate: the sensor cannot have seen beyond its range
            self.n_rejected += 1
            return False
        if self.estimate is not None:
            nu = x - self.estimate
            if nu @ np.linalg.solve(cov + self.P, nu) > GATE_CHI2:
                self.n_rejected += 1
                self._streak += 1
                if self._streak < GATE_RESET:
                    return False
                self.info = self.eta = None  # three in a row: the estimate, not the frames, is wrong
        self._streak = 0
        w = np.linalg.inv(cov)
        if self.info is None:
            self.info, self.eta = w, w @ x
        else:
            self.info, self.eta = self.info + w, self.eta + w @ x
        self.P = np.linalg.inv(self.info)
        self.estimate = self.P @ self.eta
        return True



def _quintic(p0, v0, a0, p1, T):
    """Coefficients c0..c5 of the quintic from (p0, v0, a0) to (p1, 0, 0) in T seconds (per axis, arrays)."""
    d = p1 - p0
    c3 = (20 * d - 12 * v0 * T - 3 * a0 * T**2) / (2 * T**3)
    c4 = (-30 * d + 16 * v0 * T + 3 * a0 * T**2) / (2 * T**4)
    c5 = (12 * d - 6 * v0 * T - a0 * T**2) / (2 * T**5)
    return np.array([p0, v0, a0 / 2.0, c3, c4, c5])


class ReplannedMission:
    """The base mission plus a lateral/vertical offset that is re-planned whenever the opening estimate changes."""

    def __init__(self, base):
        self.base = base
        self.total_time = base.total_time
        self.yaw = getattr(base, "yaw", 0.0)
        self.starts, self.plans = [], []   # plan i: (t0, t_d, coeffs (6, 2), target (2,))
        self.replan_times = []
        self.deadline = None
        self.target = None
        self.last_estimate = None  # the estimate used by the latest re-plan (3,)

    def _offset(self, t):
        """Offset (o_y, o_z), its rate and acceleration at time t."""
        i = bisect.bisect_right(self.starts, t) - 1
        if i < 0:
            z = np.zeros(2)
            return z, z.copy(), z.copy()
        t0, td, c, target = self.plans[i]
        if t >= td:
            return target.copy(), np.zeros(2), np.zeros(2)
        tau = t - t0
        o = c[0] + tau * (c[1] + tau * (c[2] + tau * (c[3] + tau * (c[4] + tau * c[5]))))
        od = c[1] + tau * (2 * c[2] + tau * (3 * c[3] + tau * (4 * c[4] + tau * 5 * c[5])))
        odd = 2 * c[2] + tau * (6 * c[3] + tau * (12 * c[4] + tau * 20 * c[5]))
        return o, od, odd

    def _time_at_x(self, x_target, t_from):
        """First time >= t_from at which the base reference x reaches x_target (bisection), or None."""
        lo, hi = t_from, self.total_time
        if self.base.sample(hi).p[0] < x_target:
            return None
        if self.base.sample(lo).p[0] >= x_target:
            return lo
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.base.sample(mid).p[0] >= x_target:
                hi = mid
            else:
                lo = mid
        return hi

    def update(self, t, estimate, force=False):
        """Re-plan from time t towards the estimated opening centre (3,). Returns True if it re-planned.

        `force` treats the update as a first sighting (used when course B switches to the next wall).
        """
        est = np.asarray(estimate, float)
        target = np.clip(np.array([est[1], est[2] - NOMINAL_Z]), -CLAMP, CLAMP)
        if self.last_estimate is not None and not force:  # the first sighting always re-plans
            if (np.linalg.norm(est - self.last_estimate) <= REPLAN_TOL or t - self.replan_times[-1] < REPLAN_GAP
                    or self.deadline - t < COMMIT_S):
                return False
        o, od, odd = self._offset(t)
        td = self._time_at_x(est[0] - CLEARANCE, t)
        T_a = np.sqrt(MINJERK_PEAK * np.linalg.norm(target - o) / A_MAX)
        T = max(MIN_REPLAN_S, T_a, (td - t) if td is not None else 0.0)
        td = t + T
        c = _quintic(o, od, odd, target, T)
        # a re-plan replaces any plan that starts at or after t
        while self.starts and self.starts[-1] >= t:
            self.starts.pop(); self.plans.pop()
        self.starts.append(t); self.plans.append((t, td, c, target))
        self.replan_times.append(t)
        self.deadline, self.target, self.last_estimate = td, target, est.copy()
        return True

    def sample(self, t):
        r = self.base.sample(t)
        if not self.plans:
            return r
        o, od, odd = self._offset(t)
        return Ref(p=r.p + np.array([0.0, o[0], o[1]]), v=r.v + np.array([0.0, od[0], od[1]]),
                   a=r.a + np.array([0.0, odd[0], odd[1]]), yaw=r.yaw)

    def phase(self, t):
        return self.base.phase(t)


class MultiStereoSensor:
    """Course B: one StereoSensor (one information filter) per opening, wall i seeded with [seed, i] (SPEC 10.2)."""

    def __init__(self, spec, openings, seed=0, dt=0.002):
        self.sensors = [StereoSensor(spec, op, seed=0, dt=dt) for op in openings]
        for i, sen in enumerate(self.sensors):
            sen.rng = np.random.default_rng([seed, i])

    @property
    def estimates(self):
        return [s.estimate for s in self.sensors]

    def step(self, k, p):
        """Advance every per-wall sensor; returns the indices of walls whose estimate changed."""
        return [i for i, s in enumerate(self.sensors) if s.step(k, p)]


class MultiWallReplanner:
    """Course B: the stage 5 re-planner aimed at the next wall ahead of the nominal reference (SPEC 10.2)."""

    def __init__(self, base):
        self.base = base
        self.walls = tuple(base.wall_x)
        self.inner = ReplannedMission(base)
        self.total_time = base.total_time
        self.yaw = getattr(base, "yaw", 0.0)
        self.current = 0  # the wall being targeted
        self.sighted = set()  # walls whose first real estimate has been used (that one always re-plans)

    def active_wall(self, t):
        x = self.base.sample(t).p[0]
        for i, wx in enumerate(self.walls):
            if x < wx + CLEARANCE:
                return i
        return None

    def tick(self, t, estimates):
        """Call every step: on passing a wall, re-plan at once to the next wall's estimate or its nominal centre."""
        a = self.active_wall(t)
        if a is None or a == self.current:
            return False
        self.current = a
        est = estimates[a] if estimates[a] is not None else np.array([self.walls[a], 0.0, NOMINAL_Z])
        return self.inner.update(t, est, force=True)

    def update(self, t, i, estimate):
        """Re-plan towards wall i's estimate if wall i is the active one (SPEC 9.10 rules)."""
        if i != self.current or self.active_wall(t) != i:
            return False
        first = i not in self.sighted
        self.sighted.add(i)
        return self.inner.update(t, estimate, force=first)

    @property
    def replan_times(self):
        return self.inner.replan_times

    @property
    def deadline(self):
        return self.inner.deadline

    @property
    def target(self):
        return self.inner.target

    def sample(self, t):
        return self.inner.sample(t)

    def phase(self, t):
        return self.base.phase(t)
