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
                 k_clik=0.0, leash_pos=0.02, leash_ori=0.08,
                 stretch_margin=0.0, stretch_di=0.4, q3_stretch=2.9727,
                 esc_zone=0.15, esc_theta_min=0.1, esc_k=None,
                 fid_lo_deg=0.0, fid_hi_deg=0.0):
        self.kin, self.dt = kin, dt
        self.W = np.diag([1, 1, 1, L, L, L])
        self.s0, self.lam_max = sigma0, lam_max
        self.ds, self.di = jl_ds, jl_di
        self.vmax = kin.vmax * vmax_scale
        self.acc_max = acc_max
        self.k = k_clik
        self.leash_pos, self.leash_ori = leash_pos, leash_ori
        # FIX A: elbow-stretch virtual limit. Keep the elbow >= stretch_margin rad away from the
        # straight-arm singularity on whichever side it is on, so a stop at the reach boundary
        # never lands ON the singularity (where the reverse/inward key has ~0 first-order gain).
        self.sm, self.sdi, self.q3s = stretch_margin, stretch_di, q3_stretch
        # FIX B (optional, off by default): direction-fidelity gate. Scale the whole step by g(angle
        # between achieved and commanded weighted twist): 1 below fid_lo_deg, 0 above fid_hi_deg.
        # FIX C: elbow-stretch escape. Within esc_zone of the straight arm, an INWARD demand on the
        # wrist centre has ~zero first-order gain (radial shortening is 2nd order in the bend angle),
        # so DLS damps it to nothing. Prescribe the bend rate qd3 = |v_r| / (k * max(|bend|, theta_min))
        # away from the straight configuration (on the current side), fix J3 at that rate and let the
        # existing clamp/re-solve loop make the other joints cancel J3's tangential side-effect.
        self.esc_zone, self.esc_tmin = esc_zone, esc_theta_min
        if esc_k is None:   # k = l1*l2/(l1+l2): d r / d bend = k * bend near the stretch
            qs = np.array([0.0, -1.7, q3_stretch, 0.0, -0.9, 0.0])
            _, _, pp = kin.frames(qs)
            l1 = np.linalg.norm(pp[2] - pp[1]); l2 = np.linalg.norm(kin.wrist_center(qs) - pp[2])
            esc_k = l1 * l2 / (l1 + l2)
        self.esc_k = esc_k
        self.fid = (np.cos(np.radians(fid_lo_deg)), np.cos(np.radians(fid_hi_deg))) if fid_hi_deg > 0 else None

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
        if self.sm > 0:
            d = q[2] - self.q3s
            if d != 0.0:
                gap = abs(d) - self.sm          # distance to the virtual limit (<0: inside the margin)
                cap = self.vmax[2] * np.clip(gap / max(self.sdi - self.sm, 1e-6), 0, 1)
                cap = min(cap, max(gap, 0.0) / self.dt)
                if d < 0:                       # normal branch: moving +q3 straightens the arm
                    up[2] = min(up[2], cap)
                else:                           # hyper-extended branch: moving -q3 straightens it
                    lo[2] = max(lo[2], -cap)
                lo[2] = min(lo[2], up[2])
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
        if self.esc_zone > 0:
            d = q[2] - self.q3s
            if abs(d) < self.esc_zone:
                _, _, pp = kin.frames(q)
                pe = kin.fk(q)[:3, 3]
                wc = kin.wrist_center(q)
                rv = wc - pp[1]
                rh = rv / max(np.linalg.norm(rv), 1e-9)
                v_r = float((x[:3] + np.cross(x[3:], wc - pe)) @ rh)
                if v_r < -1e-6:
                    sgn = 1.0 if d > 0 else -1.0     # bend further on the current side
                    rate = min(self.vmax[2], -v_r / (self.esc_k * max(abs(d), self.esc_tmin)))
                    qd[2] = np.clip(sgn * rate, lo[2], up[2])
                    free[2] = False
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
        if self.fid is not None:
            xa = Jw @ qd
            na, nc = np.linalg.norm(xa), np.linalg.norm(xw)
            if na > 1e-12 and nc > 1e-12:
                ca = float(xa @ xw) / (na * nc)
                g = np.clip((ca - self.fid[1]) / (self.fid[0] - self.fid[1]), 0.0, 1.0)
                qd = qd * g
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
