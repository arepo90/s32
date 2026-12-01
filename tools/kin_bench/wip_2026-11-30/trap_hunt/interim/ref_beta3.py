"""Reference: per tick bounded LSQ with off-direction residual weighted by beta:
   min || M (W J dq - W c dt) ||,  M = c^c^T + beta (I - c^c^T), + tiny damping, s.t. limits/vmax."""
import numpy as np
from scipy.optimize import lsq_linear
BETA = 3.0
class Ref:
    def __init__(self, kin, dt, beta=BETA, lam=0.002, margin=1e-4):
        self.kin, self.dt, self.lam, self.beta = kin, dt, lam, beta
        self.W = np.array([1, 1, 1, .25, .25, .25])
        self.lo = kin.lower + margin; self.hi = kin.upper - margin
    def reset(self, q0): pass
    def step(self, q, tw):
        q = np.asarray(q, float)
        if np.linalg.norm(tw) < 1e-12: return q
        c = self.W * tw; ch = c / np.linalg.norm(c)
        M = np.outer(ch, ch) + self.beta * (np.eye(6) - np.outer(ch, ch))
        J = M @ (self.W[:, None] * self.kin.jacobian(q))
        A = np.vstack([J, self.lam * np.eye(6)])
        b = np.concatenate([c * self.dt, np.zeros(6)])
        vb = self.kin.vmax * self.dt
        lb = np.maximum(-vb, self.lo - q); ub = np.minimum(vb, self.hi - q)
        ub = np.maximum(ub, lb + 1e-12)
        r = lsq_linear(A, b, bounds=(lb, ub), method='bvls')
        return np.clip(q + r.x, self.kin.lower, self.kin.upper)
def make_solver(kin, dt, **p): return Ref(kin, dt, **p)
