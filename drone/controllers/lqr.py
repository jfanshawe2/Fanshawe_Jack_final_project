"""LQR about hover: u = -K (x - x_ref), with K from the continuous algebraic Riccati equation."""
import numpy as np
from scipy.linalg import solve_continuous_are


def hover_linearization(params):
    """Continuous-time hover model x_dot = A x + B u.

    State x = [p (3), v (3), roll-pitch-yaw (3), w (3)]; input u = [df, Mx, My, Mz] with df = f - m g.
    Near hover with yaw 0 the thrust direction is (pitch, -roll, 1), so the horizontal accelerations are
    g * pitch and -g * roll; Euler-angle rates equal the body rates; w_dot = J^-1 M.
    """
    g, m = params.g, params.mass
    A = np.zeros((12, 12))
    A[0:3, 3:6] = np.eye(3)
    A[3, 7] = g
    A[4, 6] = -g
    A[6:9, 9:12] = np.eye(3)
    B = np.zeros((12, 4))
    B[5, 0] = 1.0 / m
    B[9:12, 1:4] = np.linalg.inv(params.J)
    return A, B


def rpy_from_R(R):
    """Roll, pitch, yaw (Z-Y-X convention) from a rotation matrix."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


class LQRController:
    """Hover LQR. Default weights use Bryson's rule (1 / acceptable value^2), with the acceptable values tuned so the
    closed loop matches the geometric controller's bandwidth: position poles at omega_n = 2.5 rad/s, zeta = 0.9 on every
    axis, attitude poles at 14-18 rad/s (DEV_LOG D2). Realistic for a ~1.3 kg quadrotor.

    With feedforward (default) it gets the same information as the geometric controller: the reference
    acceleration sets the tilt the path needs (pitch = a_x / g, roll = -a_y / g) and adds m a_z to the thrust.
    """

    def __init__(self, params, Q=None, R=None, feedforward=True):
        self.p = params
        self.feedforward = feedforward
        A, B = hover_linearization(params)
        if Q is None:
            # acceptable values found by matching closed-loop poles (DEV_LOG D2):
            # position 0.373 m, velocity 0.836 m/s, roll/pitch 0.237 rad, yaw 0.0169 rad, roll/pitch rate 5.61 rad/s,
            # yaw rate 0.400 rad/s
            Q = np.diag(1.0 / np.array([0.3732] * 3 + [0.8359] * 3 + [0.2365, 0.2365, 0.0169]
                                       + [5.6097, 5.6097, 0.3996]) ** 2)
        if R is None:
            # extra thrust 3.09 N, roll/pitch moment 1.96 N m, yaw moment 0.316 N m
            R = np.diag(1.0 / np.array([3.085, 1.9607, 1.9607, 0.316]) ** 2)
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)
        self.A, self.B, self.Q, self.R = A, B, Q, R

    def compute(self, state, ref):
        rpy = rpy_from_R(state.R)
        yaw_err = (rpy[2] - ref.yaw + np.pi) % (2 * np.pi) - np.pi
        a = np.asarray(ref.a, float) if self.feedforward else np.zeros(3)
        g, m = self.p.g, self.p.mass
        roll_ref, pitch_ref = -a[1] / g, a[0] / g  # inverse of x'' = g pitch, y'' = -g roll
        x = np.concatenate([state.p - ref.p, state.v - ref.v, [rpy[0] - roll_ref, rpy[1] - pitch_ref, yaw_err], state.w])
        u = -self.K @ x
        return m * g + m * a[2] + u[0], u[1:4]
