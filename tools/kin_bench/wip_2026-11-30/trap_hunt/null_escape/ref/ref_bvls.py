"""Reference (not a product solver): per-tick bounded least squares
   min ||Jw dq - cw dt||  s.t. joint box (limits incl. exponential approach) and |dq| <= vmax dt.
Greedy upper-ish bound on achievable progress; it accepts any off-motion."""
import numpy as np
from scipy.optimize import lsq_linear

L = 0.25
W = np.array([1, 1, 1, L, L, L])


class Ref:
    def __init__(self, kin, dt, k_lim=6.0):
        self.kin, self.dt, self.k_lim = kin, dt, k_lim

    def reset(self, q0):
        pass

    def step(self, q, twist):
        kin, dt = self.kin, self.dt
        q = np.asarray(q, float)
        if np.linalg.norm(twist) < 1e-12:
            return q.copy()
        Jw = W[:, None] * kin.jacobian(q)
        hu = np.maximum(kin.upper - 1e-4 - q, 0)
        hl = np.maximum(q - kin.lower - 1e-4, 0)
        ub = np.minimum(kin.vmax * 0.98 * dt, np.minimum(self.k_lim * hu * dt, hu))
        lb = -np.minimum(kin.vmax * 0.98 * dt, np.minimum(self.k_lim * hl * dt, hl))
        ub = np.maximum(ub, lb + 1e-12)
        r = lsq_linear(Jw, W * twist * dt, bounds=(lb, ub), method='bvls')
        return np.clip(q + r.x, kin.lower, kin.upper)


def make_solver(kin, dt, **p):
    return Ref(kin, dt, **p)
