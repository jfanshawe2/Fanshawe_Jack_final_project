"""Convert between rotor thrusts and the total thrust and body moment (SPEC section 2)."""
import numpy as np


def mixer_matrix(params):
    """Return A (4x4) with [f, Mx, My, Mz] = A @ T.

    Each rotor pushes along body +z at (x_i, y_i) from the centre of mass, giving the moment
    (y_i T_i, -x_i T_i, 0), plus a yaw moment k_i T_i from its drag torque.
    """
    x, y = params.r[:, 0], params.r[:, 1]
    return np.vstack([np.ones(4), y, -x, params.k])


def thrusts_from_wrench(params, f, M):
    """Rotor thrusts [N] that produce total thrust f [N] and moment M [N m], clipped to the motor limits."""
    T = np.linalg.solve(mixer_matrix(params), np.concatenate([[f], np.asarray(M, float)]))
    return np.clip(T, params.t_min, params.t_max)


def wrench_from_thrusts(params, T):
    """Total thrust f [N] and body moment M (3,) [N m] produced by rotor thrusts T (4,) [N]."""
    out = mixer_matrix(params) @ np.asarray(T, float)
    return out[0], out[1:]
