# Interim snapshot from the offline solver benchmark (candidate: dls_tuned).
"""Baseline (b): a properly tuned adaptive *isotropic* DLS servo.

    Jw = W J,  W = diag(1,1,1,L,L,L)          (unit-consistent weighting)
    lam^2 = lam_max^2 (1 - (s_min/s0)^2)  if s_min < s0 else 0     (Nakamura-Hanafusa /
                                                                    Chiaverini adaptive damping)
    qd = Jw^T (Jw Jw^T + lam^2 I)^-1 W x_cmd   (computed via SVD: sum s_i/(s_i^2+lam^2) (u_i.x) v_i)

Joint limits: velocity damper (Faverjon-Tournassoud style) per joint,
    qd_i <= vmax * clip((d_hi - ds)/(di - ds), 0, 1),  qd_i >= -vmax * clip((d_lo - ds)/(di - ds), 0, 1)
plus a one-step guard  |qd_i| dt <= d - ds.  A joint that would violate its damper bound
is *clamped* at the bound and its column is removed; the remaining joints re-solve the
residual task with the same DLS (iterated, at most n times).  This is the standard
"joint clamping" companion of DLS -- no QP, no null-space objective.

Speed: uniform (direction-preserving) scaling of qd to the 1.5 rad/s ceiling.
Smoothness: a symmetric joint-acceleration limit (acc_max=20 rad/s^2) applied as a uniform blend
toward the previous qd.  Optional CLIK pose leash (k_clik, off by default -- measured to cost
more "off" than it saves; see NOTES.md).  Defaults were grid-tuned (grid.py, g1.out, g2.out).
"""

import numpy as np


class DLSTuned:
    def __init__(self, kin, dt, L=0.25, sigma0=0.04, lam_max=0.02,
                 jl_ds=0.005, jl_di=0.20, vmax_scale=1.0, acc_max=20.0,
                 k_clik=0.0, leash_pos=0.02, leash_ori=0.08):
        self.kin, self.dt = kin, dt
        self.W = np.diag([1, 1, 1, L, L, L])
        self.s0, self.lam_max = sigma0, lam_max
        self.ds, self.di = jl_ds, jl_di
        self.vmax = kin.vmax * vmax_scale
        self.acc_max = acc_max
        self.k = k_clik
        self.leash_pos, self.leash_ori = leash_pos, leash_ori

    def reset(self, q0):
        self.qd_prev = np.zeros(6)
        self.ref = None

    def _dls(self, Jw, x):
        U, S, Vt = np.linalg.svd(Jw, full_matrices=False)
        smin = S[-1] if S.size else 0.0
        lam2 = self.lam_max ** 2 * (1 - (smin / self.s0) ** 2) if smin < self.s0 else 0.0
        f = S / (S * S + lam2 + 1e-300)
        return Vt.T @ (f * (U.T @ x))

    def _bounds(self, q):
        dlo = q - self.kin.lower
        dhi = self.kin.upper - q
        span = self.di - self.ds
        up = self.vmax * np.clip((dhi - self.ds) / span, 0, 1)
        lo = -self.vmax * np.clip((dlo - self.ds) / span, 0, 1)
        up = np.minimum(up, np.maximum(dhi - self.ds, 0) / self.dt)
        lo = np.maximum(lo, -np.maximum(dlo - self.ds, 0) / self.dt)
        return lo, up

    def step(self, q, twist):
        q = np.asarray(q, float)
        x = np.asarray(twist, float).copy()
        kin = self.kin
        if self.k > 0:
            T = kin.fk(q)
            if self.ref is None:
                self.ref = [T[:3, 3].copy(), T[:3, :3].copy()]
            p, R = self.ref
            p = p + x[:3] * self.dt
            R = _rexp(x[3:] * self.dt) @ R
            e = kin.pose_error(np.block([[R, p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), T)
            ne, no = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if ne > self.leash_pos:
                p = T[:3, 3] + e[:3] * self.leash_pos / ne
                e[:3] *= self.leash_pos / ne
            if no > self.leash_ori:
                e[3:] *= self.leash_ori / no
                R = _rexp(e[3:]) @ T[:3, :3]
            self.ref = [p, R]
            x = x + self.k * e
        if not np.any(x):
            self.qd_prev = np.zeros(6)
            return q.copy()
        Jw = self.W @ kin.jacobian(q)
        xw = self.W @ x
        lo, up = self._bounds(q)
        free = np.ones(6, bool)
        qd = np.zeros(6)
        for _ in range(6):
            res = xw - Jw[:, ~free] @ qd[~free]
            qd_f = self._dls(Jw[:, free], res)
            qd[free] = qd_f
            s = np.max(np.abs(qd) / self.vmax)
            qd_s = qd / s if s > 1 else qd
            viol = np.maximum(qd_s - up, lo - qd_s)
            viol[~free] = -1
            j = int(np.argmax(viol))
            if viol[j] <= 1e-12:
                qd = qd_s
                break
            free[j] = False
            qd[j] = np.clip(qd_s[j], lo[j], up[j])
            if not free.any():
                break
        else:
            pass
        s = np.max(np.abs(qd) / self.vmax)
        if s > 1:
            qd /= s
        qd = np.clip(qd, lo, up)
        if self.acc_max > 0:
            d = qd - self.qd_prev
            a = np.max(np.abs(d)) / self.dt
            if a > self.acc_max:
                qd = self.qd_prev + d * (self.acc_max / a)
                qd = np.clip(qd, lo, up)
        self.qd_prev = qd
        return np.clip(q + qd * self.dt, kin.lower, kin.upper)


def _rexp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def make_solver(kin, dt, **params):
    return DLSTuned(kin, dt, **params)
