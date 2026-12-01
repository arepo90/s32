"""Pure FZI-style forward-dynamics servo (reference / ablation for solver.py).

No Jacobian inversion. Per 10 ms tick:
  target pose += stick twist * dt   (leashed to the current pose)
  F   = Kp e + Kd (twist_cmd - J qd)          (weighted Cartesian PD, feed-forward velocity)
  tau = J^T F - Dq qd + tau_limits
  qdd = M_v^-1 tau,  M_v = M_link(q) + armature        (n_sub explicit sub-steps)
  clamp |qdd| <= amax, |qd| <= vmax (uniform scaling), brake before position limits.

This is the textbook version: no singularity-specific additions.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastkin import FastKin  # noqa: E402

URDF = os.environ.get('ARM_URDF', '/home/arepo/s32/src/arm_description/urdf/dicerox_full.urdf')


def rot_log(R):
    c = min(1.0, max(-1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5))
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    if math.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        return A[:, k] / math.sqrt(max(A[k, k], 1e-12)) * th
    return th / (2.0 * math.sin(th)) * v


def rot_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


class FwdDynPure:
    def __init__(self, kin, dt, L=0.25, kp=2500.0, kd=200.0, dq=0.02, armature=0.01, mscale=1.0,
                 n_sub=10, amax=25.0, leash=0.03, lim_band=0.15, lim_k=2.0, brake_a=15.0, **_):
        self.kin, self.dt = kin, dt
        self.fk = FastKin(kin, URDF)
        self.w = np.array([1, 1, 1, L, L, L], float)
        self.kp, self.kd, self.dq = kp, kd, dq
        self.arm = np.full(6, armature) if np.isscalar(armature) else np.asarray(armature, float)
        self.mscale = mscale
        self.n_sub, self.amax, self.leash = int(n_sub), amax, leash
        self.lim_band, self.lim_k, self.brake_a = lim_band, lim_k, brake_a
        self.lo, self.hi, self.vmax = kin.lower.copy(), kin.upper.copy(), kin.vmax.copy()

    def reset(self, q0):
        q0 = np.asarray(q0, float)
        R, p, _, _ = self.fk.fk_jac(q0)
        self.pt, self.Rt = p.copy(), R.copy()
        self.qd = np.zeros(6)

    def _limit_torque(self, q):
        tau = np.zeros(6)
        dlo = q - self.lo
        dhi = self.hi - q
        b = self.lim_band
        m = dlo < b
        tau[m] += self.lim_k * ((b - dlo[m]) / b) ** 2
        m = dhi < b
        tau[m] -= self.lim_k * ((b - dhi[m]) / b) ** 2
        return tau

    def step(self, q, twist):
        q = np.asarray(q, float).copy()
        twist = np.asarray(twist, float)
        dt = self.dt
        w = self.w
        # 1. integrate the stick into the target pose
        self.pt = self.pt + twist[:3] * dt
        self.Rt = rot_exp(twist[3:] * dt) @ self.Rt
        R, p, J, fr = self.fk.fk_jac(q)
        e = np.concatenate([self.pt - p, rot_log(self.Rt @ R.T)])
        ew = w * e
        n = np.linalg.norm(ew)
        if n > self.leash:   # leash: drag the target back toward the arm
            ew *= self.leash / n
            e = ew / w
            self.pt = p + e[:3]
            self.Rt = rot_exp(e[3:]) @ R
        Jw = w[:, None] * J
        cw = w * twist
        M = self.mscale * (self.fk.inertia(fr) + np.diag(self.arm))
        Minv = np.linalg.inv(M)   # SPD, never singular (inertia, not Jacobian)
        h = dt / self.n_sub
        qd = self.qd
        q0 = q.copy()
        for _ in range(self.n_sub):
            ews = ew - Jw @ (q - q0)                     # linearised error within the tick
            F = self.kp * ews + self.kd * (cw - Jw @ qd)
            tau = Jw.T @ F - self.dq * qd + self._limit_torque(q)
            qdd = Minv @ tau
            a = np.max(np.abs(qdd)) / self.amax
            if a > 1.0:
                qdd = qdd / a
            qd = qd + h * qdd
            s = np.max(np.abs(qd) / self.vmax)
            if s > 1.0:
                qd = qd / s
            # brake so each joint can stop before its limit
            vb_hi = np.sqrt(2.0 * self.brake_a * np.maximum(self.hi - q, 0.0))
            vb_lo = -np.sqrt(2.0 * self.brake_a * np.maximum(q - self.lo, 0.0))
            qd = np.minimum(np.maximum(qd, vb_lo), vb_hi)
            q = q + h * qd
            q = np.minimum(np.maximum(q, self.lo), self.hi)
        self.qd = qd
        return q


def make_solver(kin, dt, **params):
    return FwdDynPure(kin, dt, **params)
