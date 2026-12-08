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
    """Hover LQR. Defaults use Bryson's rule: the largest acceptable value of each state and input.

    With feedforward (default) it gets the same information as the geometric controller: the reference
    acceleration sets the tilt the path needs (pitch = a_x / g, roll = -a_y / g) and adds m a_z to the thrust.
    """

    def __init__(self, params, Q=None, R=None, feedforward=True):
        self.p = params
        self.feedforward = feedforward
        A, B = hover_linearization(params)
        if Q is None:
            # acceptable: 0.1 m position, 0.5 m/s speed, 0.2 rad tilt (0.3 rad yaw), 1 rad/s body rate
            Q = np.diag(1.0 / np.array([0.1] * 3 + [0.5] * 3 + [0.2, 0.2, 0.3] + [1.0] * 3) ** 2)
        if R is None:
            # acceptable: 4 N of extra thrust, 0.2 N m roll/pitch moment, 0.05 N m yaw moment
            R = np.diag(1.0 / np.array([4.0, 0.2, 0.2, 0.05]) ** 2)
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
