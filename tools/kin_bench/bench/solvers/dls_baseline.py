"""Reference baseline: adaptive isotropic DLS (Nakamura-Hanafusa damping),
uniform velocity scaling and hard position clamping. This is the classic
"custom DLS servo" the user reported singularity trouble with."""

import numpy as np


class DLS:
    def __init__(self, kin, dt, lam_max=0.05, w0=0.04, L=0.25):
        self.kin, self.dt, self.lam_max, self.w0 = kin, dt, lam_max, w0
        self.Wt = np.diag([1, 1, 1, L, L, L])

    def reset(self, q0):
        pass

    def step(self, q, twist):
        J = self.Wt @ self.kin.jacobian(q)
        w = np.sqrt(max(np.linalg.det(J @ J.T), 0.0))
        lam2 = self.lam_max ** 2 * (1 - (w / self.w0) ** 2) if w < self.w0 else 0.0
        qd = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), self.Wt @ twist)
        s = np.max(np.abs(qd) / self.kin.vmax)
        if s > 1:
            qd /= s
        return np.clip(q + qd * self.dt, self.kin.lower, self.kin.upper)


def make_solver(kin, dt, **params):
    return DLS(kin, dt, **params)
