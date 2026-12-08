"""MPPI drone controller: plans collective thrust and body rates with its own model of the drone (SPEC 6)."""
import numpy as np

from ..mppi_core import mppi_update, shift

E3 = np.array([0.0, 0.0, 1.0])


def _skew_batch(a):
    """(K, 3) -> (K, 3, 3) skew-symmetric matrices."""
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -a[..., 2], a[..., 1]
    K[..., 1, 0], K[..., 1, 2] = a[..., 2], -a[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -a[..., 1], a[..., 0]
    return K


def _exp_so3_batch(phi):
    """Rodrigues: exp([phi]x) for a batch of rotation vectors phi (K, 3)."""
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    Kx = _skew_batch(phi)
    small = th < 1e-8
    th_safe = np.where(small, 1.0, th)
    a = np.where(small, 1.0, np.sin(th_safe) / th_safe)
    b = np.where(small, 0.5, (1 - np.cos(th_safe)) / th_safe**2)
    return np.eye(3) + a * Kx + b * (Kx @ Kx)


def internal_dynamics(params, X, V, dt):
    """One step of MPPI's internal model for a batch: X (K, 15) = [p, v, R row-major], V (K, 4) = [f, wx, wy, wz]."""
    p, v, R = X[:, 0:3], X[:, 3:6], X[:, 6:15].reshape(-1, 3, 3)
    acc = (V[:, 0] / params.mass)[:, None] * R[:, :, 2] - params.g * E3
    v = v + acc * dt
    p = p + v * dt
    R = R @ _exp_so3_batch(V[:, 1:4] * dt)
    return np.concatenate([p, v, R.reshape(-1, 9)], axis=1)


def internal_rollout(params, x0, U, dt):
    """Roll the internal model forward from x0 (15,) under the plan U (H, 4); returns X (H + 1, 15)."""
    X = [np.asarray(x0, float)]
    for u in np.asarray(U, float):
        X.append(internal_dynamics(params, X[-1][None], u[None], dt)[0])
    return np.array(X)


class MPPIController:
    """Sampling-based model predictive control with a body-rate inner loop.

    Every `plan_dt` seconds it samples `n_samples` perturbed plans over `horizon` seconds, simulates each with its
    internal model (built from `params`, so a wrong drone gives a wrong model), scores them against the mission's
    reference over the horizon, and blends them. Between replans it holds the first planned [f, w]; a 500 Hz rate loop
    turns the planned body rate into a moment.
    """

    def __init__(self, params, mission, horizon=1.0, plan_dt=0.04, n_samples=1024, lam=None, seed=0,
                 sim_dt=0.002, k_rate=20.0, noise_sigma=(1.0, 0.3, 0.3, 0.15), weights=None, target_ess=32,
                 include_nominal=True, smooth=0.8):
        self.p, self.mission = params, mission
        self.H = int(round(horizon / plan_dt))
        # lam=None: the temperature adapts each update so about target_ess samples share the weight
        self.plan_dt, self.sim_dt, self.n_samples = plan_dt, sim_dt, n_samples
        self.lam, self.target_ess = (1.0 if lam is None else lam), (target_ess if lam is None else None)
        self.k_rate = k_rate
        self.include_nominal, self.smooth = include_nominal, smooth
        self.sigma = np.asarray(noise_sigma, float)
        mg = params.mass * params.g
        self.u_min = np.array([0.0, -4.0, -4.0, -2.0])
        self.u_max = np.array([4 * params.t_max, 4.0, 4.0, 2.0])
        # cost weights: position, velocity, thrust away from hover, body rate, tilt, terminal position/velocity
        self.wts = dict(q_p=200.0, q_v=10.0, r_f=0.05, r_w=0.5, q_tilt=20.0, q_yaw=5.0, q_p_end=400.0, q_v_end=40.0)
        if weights:
            self.wts.update(weights)
        self.seed = seed
        self.reset()

    def reset(self):
        """Start a new flight: clock to zero, hover plan, re-seeded noise (drone.sim.run calls this)."""
        mg = self.p.mass * self.p.g
        self.rng = np.random.default_rng(self.seed)
        self.U = np.tile([mg, 0.0, 0.0, 0.0], (self.H, 1))
        self.t = 0.0
        self.next_plan = 0.0
        self.u_now = self.U[0].copy()
        self.last_info = None

    def _refs(self, t0):
        ts = t0 + self.plan_dt * np.arange(self.H + 1)
        r = [self.mission.sample(t) for t in ts]
        return np.array([x.p for x in r]), np.array([x.v for x in r])

    def _plan(self, x0):
        P_ref, V_ref = self._refs(self.t)
        yaw_ref = self.mission.sample(self.t).yaw
        w, mg, dt = self.wts, self.p.mass * self.p.g, self.plan_dt

        def cost(X, V, k):
            ep = X[:, 0:3] - P_ref[k]
            ev = X[:, 3:6] - V_ref[k]
            tilt = 1.0 - X[:, 14]  # 1 - R33
            yaw_err = np.arctan2(X[:, 9], X[:, 6]) - yaw_ref  # heading of the body x axis: atan2(R21, R11)
            yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
            return dt * (w["q_p"] * np.sum(ep**2, 1) + w["q_v"] * np.sum(ev**2, 1)
                         + w["r_f"] * (V[:, 0] - mg) ** 2 + w["r_w"] * np.sum(V[:, 1:4] ** 2, 1)
                         + w["q_tilt"] * tilt + w["q_yaw"] * yaw_err**2)

        def terminal(X):
            return (w["q_p_end"] * np.sum((X[:, 0:3] - P_ref[-1]) ** 2, 1)
                    + w["q_v_end"] * np.sum((X[:, 3:6] - V_ref[-1]) ** 2, 1))

        def dynamics(X, V):
            return internal_dynamics(self.p, X, V, dt)

        self.U, self.last_info = mppi_update(self.U, x0, dynamics, cost, self.sigma, self.lam, self.n_samples,
                                             self.rng, terminal=terminal, u_min=self.u_min, u_max=self.u_max,
                                             target_ess=self.target_ess,
                                             include_nominal=self.include_nominal, smooth=self.smooth)

    def compute(self, state, ref):
        if self.t >= self.next_plan - 1e-9:
            if self.t > 0:
                self.U = shift(self.U)
            self._plan(np.concatenate([state.p, state.v, state.R.reshape(9)]))
            self.u_now = self.U[0].copy()
            self.next_plan += self.plan_dt
        self.t += self.sim_dt
        f, w_plan = self.u_now[0], self.u_now[1:4]
        J = self.p.J
        M = J @ (self.k_rate * (w_plan - state.w)) + np.cross(state.w, J @ state.w)
        return f, M
