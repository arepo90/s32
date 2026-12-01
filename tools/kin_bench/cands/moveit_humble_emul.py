"""Emulation of MoveIt 2 Humble moveit_servo singularity handling (servo_calcs.cpp,
velocityScalingFactorForSingularity): plain SVD pseudo-inverse; condition number kappa
of J; if moving TOWARD the singularity (step along the last left-singular vector, sign
fixed by a probe step) scale linearly between lower (17) and hard_stop (30) thresholds,
and HALT (zero) above hard_stop. Then joint velocity scaling and position-limit halt."""
import numpy as np

class Emul:
    def __init__(self, kin, dt, lower=17.0, hard=30.0, leave_mult=None):
        self.kin, self.dt, self.lo, self.hi, self.lm = kin, dt, lower, hard, leave_mult
    def reset(self, q0): pass
    def step(self, q, tw):
        J = self.kin.jacobian(q)
        U, S, Vt = np.linalg.svd(J)
        Sinv = np.where(S > 1e-9, 1 / np.maximum(S, 1e-12), 0.0)
        Jp = Vt.T @ np.diag(Sinv) @ U.T
        qd = Jp @ tw
        kappa = S[0] / max(S[-1], 1e-12)
        u = U[:, -1]
        dq = Jp @ (u / 100.0)
        J2 = self.kin.jacobian(q + dq)
        k2 = np.linalg.cond(J2)
        if k2 < kappa: u = -u   # u points toward singularity
        scale = 1.0
        toward = np.dot(u, tw) > 0
        lo, hi = self.lo, self.hi
        if self.lm is not None and not toward:   # Jazzy-style: also slow when leaving, at multiplied thresholds
            lo, hi = lo * self.lm, hi * self.lm
            toward = True
        if toward and lo < kappa < hi: scale = 1 - (kappa - lo) / (hi - lo)
        elif toward and kappa >= hi: scale = 0.0
        qd = qd * scale
        if not np.all(np.isfinite(qd)): qd[:] = 0
        s = np.max(np.abs(qd) / self.kin.vmax)
        if s > 1: qd /= s
        qn = q + qd * self.dt
        if np.any(qn < self.kin.lower) or np.any(qn > self.kin.upper):  # servo halts at limits
            return q.copy()
        return qn

def make_solver(kin, dt, **p): return Emul(kin, dt, **p)
