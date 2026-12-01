"""Reference servo: per tick, bounded least squares  min ||W J dq - W c dt||^2 + lam^2||dq||^2
s.t. joint position limits and vmax. No escape logic, no leash. Used only as a yardstick."""
import numpy as np
from scipy.optimize import lsq_linear

class Ref:
    def __init__(self, kin, dt, lam=0.002, margin=1e-4):
        self.kin, self.dt, self.lam = kin, dt, lam
        self.W = np.array([1, 1, 1, .25, .25, .25])
        self.lo = kin.lower + margin; self.hi = kin.upper - margin
    def reset(self, q0): pass
    def step(self, q, tw):
        q = np.asarray(q, float)
        if np.linalg.norm(tw) < 1e-12: return q
        J = self.W[:, None] * self.kin.jacobian(q)
        A = np.vstack([J, self.lam * np.eye(6)])
        b = np.concatenate([self.W * tw * self.dt, np.zeros(6)])
        vb = self.kin.vmax * self.dt
        lb = np.maximum(-vb, self.lo - q); ub = np.minimum(vb, self.hi - q)
        ub = np.maximum(ub, lb + 1e-12)
        r = lsq_linear(A, b, bounds=(lb, ub), method='bvls')
        return np.clip(q + r.x, self.kin.lower, self.kin.upper)

def make_solver(kin, dt, **p): return Ref(kin, dt, **p)
