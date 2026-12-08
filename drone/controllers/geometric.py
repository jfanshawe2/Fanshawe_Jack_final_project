"""Geometric tracking controller on SE(3) (Lee, Leok and McClamroch, 2010)."""
import numpy as np

E3 = np.array([0.0, 0.0, 1.0])


def vee(S):
    """Vector from a skew-symmetric matrix."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


class GeometricController:
    """F_des = -kx e_x - kv e_v + m g e3 + m a_d; f = F_des . R e3; attitude tracks b3_d = F_des / |F_des|.

    Gains may be scalars or 3-vectors. Left as None they are set from the drone's mass and inertia:
    position natural frequency 2.5 rad/s with damping 0.9, attitude 18 rad/s with damping 0.8.
    """

    def __init__(self, params, kx=None, kv=None, kR=None, kw=None):
        self.p = params
        m, Jd = params.mass, np.diag(params.J)
        wn_pos, z_pos, wn_att, z_att = 2.5, 0.9, 18.0, 0.8
        self.kx = np.broadcast_to(m * wn_pos**2 if kx is None else kx, 3).astype(float)
        self.kv = np.broadcast_to(2 * z_pos * m * wn_pos if kv is None else kv, 3).astype(float)
        self.kR = np.broadcast_to(Jd * wn_att**2 if kR is None else kR, 3).astype(float)
        self.kw = np.broadcast_to(2 * z_att * Jd * wn_att if kw is None else kw, 3).astype(float)

    def compute(self, state, ref):
        m, g, J = self.p.mass, self.p.g, self.p.J
        ex, ev = state.p - ref.p, state.v - ref.v
        F = -self.kx * ex - self.kv * ev + m * g * E3 + m * np.asarray(ref.a)
        f = float(F @ (state.R @ E3))
        b3d = F / np.linalg.norm(F)
        b1c = np.array([np.cos(ref.yaw), np.sin(ref.yaw), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])
        eR = 0.5 * vee(Rd.T @ state.R - state.R.T @ Rd)
        ew = state.w  # desired body rate taken as zero: the moves are slow and smooth
        M = -self.kR * eR - self.kw * ew + np.cross(state.w, J @ state.w)
        return f, M
