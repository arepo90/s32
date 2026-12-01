"""qp_dik: constrained-QP differential IK servo for the dicerox arm (v0)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qp import solve_qp  # noqa: E402


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rot_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    K = _skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _rot_log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    if np.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        ax = A[:, k] / np.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return th / (2.0 * np.sin(th)) * v


def _smooth(x):
    """C1 smoothstep on [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class QPServo:
    def __init__(self, kin, dt,
                 L=0.25,              # m, angular-row weight (same as the metric)
                 w_lin=2.0,           # translation priority weight
                 w_ang=1.0,           # rotation weight
                 rho_scale=0.1,       # cost of slowing down vs. cost of off-direction error
                 sigma0=0.06,         # SVD damping onset (weighted sigma)
                 lam_max=0.05,        # peak per-mode damping
                 mu=1e-4,             # isotropic regularisation (toward preferred qdot)
                 kappa=0.0,           # qdot smoothing weight
                 vmax_frac=0.97,      # fraction of kin.vmax used as hard bound
                 amax=25.0,           # rad/s^2 acceleration box
                 rho_i=0.25,          # rad, joint-limit damper influence distance
                 elbow_q3=2.9727,     # stretched-elbow angle
                 elbow_margin=0.12,   # rad, keep-out band around full stretch
                 k_fb=5.0,            # 1/s CLIK gain
                 leash_p=0.01,        # m
                 leash_r=0.04,        # rad
                 swing=True,          # wrist reconfiguration bias
                 k_sw=3.0,            # 1/s swing gain
                 v_sw=1.2,            # rad/s swing speed cap
                 sw_vcap=0.8,         # rad/s J4/J6 budget before reconfiguring
                 sw_margin=0.06,      # rad, keep swing target off the limits
                 sw_demand=0.05,      # rad/s wrist demand for full swing gain
                 ):
        self.kin, self.dt = kin, dt
        self.L = L
        self.Wm = np.array([1, 1, 1, L, L, L], float)          # metric weights
        self.Wt = np.array([w_lin] * 3 + [w_ang * L] * 3, float)
        self.rho_scale, self.sigma0, self.lam_max, self.mu, self.kappa = rho_scale, sigma0, lam_max, mu, kappa
        self.vmax = kin.vmax * vmax_frac
        self.amax = amax
        self.rho_i = rho_i
        self.lo, self.hi = kin.lower.copy(), kin.upper.copy()
        self.elbow_q3, self.elbow_margin = elbow_q3, elbow_margin
        self.k_fb, self.leash_p, self.leash_r = k_fb, leash_p, leash_r
        self.swing, self.k_sw, self.v_sw, self.sw_vcap = swing, k_sw, v_sw, sw_vcap
        self.sw_margin, self.sw_demand = sw_margin, sw_demand
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------
    def reset(self, q0):
        q0 = np.asarray(q0, float)
        T = self.kin.fk(q0)
        self.p_ref, self.R_ref = T[:3, 3].copy(), T[:3, :3].copy()
        self.qd_prev = np.zeros(6)
        self.sw_dir = 0.0
        self.elbow_side = 1.0 if q0[2] >= self.elbow_q3 else -1.0
        self.info = {}

    # ------------------------------------------------------------------
    def _jac(self, q):
        T, z, p = self.kin.frames(q)
        pe = T[:3, 3]
        J = np.empty((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(z[i], pe - p[i])
            J[3:, i] = z[i]
        return T, z, p, J

    def _bounds(self, q):
        """Box on qdot: velocity, acceleration, position dampers (priority: position > vel > acc)."""
        vm, dt = self.vmax, self.dt
        lb, ub = -vm.copy(), vm.copy()
        # Faverjon-Tournassoud style dampers (rho_s = 0: never pushes out, never enters)
        dlo, dhi = q - self.lo, self.hi - q
        lb = np.maximum(lb, -vm * np.clip(dlo / self.rho_i, 0.0, 1.0))
        ub = np.minimum(ub, vm * np.clip(dhi / self.rho_i, 0.0, 1.0))
        # elbow stretch keep-out band (boundary singularity treated as a joint limit)
        if self.elbow_side < 0:
            d = (self.elbow_q3 - self.elbow_margin) - q[2]
            ub[2] = min(ub[2], vm[2] * np.clip(d / self.rho_i, -1.0, 1.0))
        else:
            d = q[2] - (self.elbow_q3 + self.elbow_margin)
            lb[2] = max(lb[2], -vm[2] * np.clip(d / self.rho_i, -1.0, 1.0))
        # acceleration box (lowest priority: only applied where compatible)
        alo, ahi = self.qd_prev - self.amax * dt, self.qd_prev + self.amax * dt
        lb2, ub2 = np.maximum(lb, alo), np.minimum(ub, ahi)
        bad = lb2 > ub2
        # the inconsistent case: keep the position/velocity bound, as close to qd_prev as allowed
        for i in np.where(bad)[0]:
            v = np.clip(self.qd_prev[i], lb[i], ub[i])
            lb2[i] = ub2[i] = v
        # hard guard: never step past a limit
        lb2 = np.maximum(lb2, (self.lo - q) / dt)
        ub2 = np.minimum(ub2, (self.hi - q) / dt)
        lb2 = np.minimum(lb2, ub2)
        return lb2, ub2

    def _swing_pref(self, q, z, p, T, J, xd):
        """Preferred J4/J6 counter-rotation that turns the J5 axis toward the
        wrist angular velocity the straight wrist cannot produce."""
        pe = T[:3, 3]
        wc = p[4]
        M = np.empty((6, 6))
        M[:, :3] = J[:, :3]
        M[:3, 3:] = -_skew(pe - wc)
        M[3:, 3:] = np.eye(3)
        MW = M * self.Wm[:, None]
        sol = MW.T @ np.linalg.solve(MW @ MW.T + 1e-4 * np.eye(6), self.Wm * xd)
        ww = sol[3:]
        a4, a5 = z[3], z[4]
        n = np.cross(a4, a5)
        n /= max(np.linalg.norm(n), 1e-9)
        al, be = float(ww @ a5), float(ww @ n)
        mag = np.hypot(al, be)
        s5 = abs(np.sin(q[4]))
        need = abs(be) / (max(s5, 1e-3) * self.sw_vcap)
        gate = _smooth((need - 0.5) / 0.5) * _smooth(mag / self.sw_demand)
        if gate <= 0.0:
            self.sw_dir = 0.0
            return np.zeros(6), 0.0
        d1 = np.arctan2(be, al)
        d2 = d1 - np.pi * np.sign(d1) if d1 != 0 else np.pi
        m = self.sw_margin
        dmin = max(self.lo[3] + m - q[3], q[5] - (self.hi[5] - m))
        dmax = min(self.hi[3] - m - q[3], q[5] - (self.lo[5] + m))
        best, bscore = 0.0, -np.inf
        for dd in (d1, d2):
            dc = float(np.clip(dd, dmin, dmax)) if dmin <= dmax else 0.0
            score = np.cos(dd - dc) - 0.05 * abs(dc)
            if self.sw_dir != 0.0 and np.sign(dc) == self.sw_dir:
                score += 0.1                       # hysteresis
            elif q[4] != 0.0 and np.sign(dc) == np.sign(be * q[4]):
                score += 0.02                      # agree with first-order effect
            if score > bscore:
                best, bscore = dc, score
        r = np.clip(self.k_sw * best, -self.v_sw, self.v_sw) * gate
        self.sw_dir = float(np.sign(best)) if abs(best) > 1e-3 else 0.0
        pref = np.zeros(6)
        pref[3], pref[5] = r, -r
        return pref, gate

    # ------------------------------------------------------------------
    def step(self, q, twist):
        q = np.asarray(q, float)
        twist = np.asarray(twist, float)
        dt = self.dt
        T, z, p, J = self._jac(q)
        released = not np.any(np.abs(twist) > 1e-9)
        if released:
            self.p_ref, self.R_ref = T[:3, 3].copy(), T[:3, :3].copy()
            fb = np.zeros(6)
        else:
            ep = self.p_ref - T[:3, 3]
            er = _rot_log(self.R_ref @ T[:3, :3].T)
            npn, nrn = np.linalg.norm(ep), np.linalg.norm(er)
            if npn > self.leash_p:
                ep *= self.leash_p / npn
                self.p_ref = T[:3, 3] + ep
            if nrn > self.leash_r:
                er *= self.leash_r / nrn
                self.R_ref = _rot_exp(er) @ T[:3, :3]
            fb = self.k_fb * np.concatenate([ep, er])

        v = twist.copy()
        # --- weighted SVD for selective damping
        JW = J * self.Wm[:, None]
        U, S, Vt = np.linalg.svd(JW)
        lam2 = np.where(S < self.sigma0, self.lam_max ** 2 * (1.0 - (S / self.sigma0) ** 2), 0.0)
        D = (Vt.T * lam2) @ Vt

        pref = np.zeros(6)
        gate = 0.0
        if self.swing and not released:
            pref, gate = self._swing_pref(q, z, p, T, J, v + fb)

        # --- QP in x = [qd(6), s_lin, s_ang]
        Wt = self.Wt
        A = np.zeros((6, 8))
        A[:, :6] = J * Wt[:, None]
        vl = np.concatenate([v[:3], np.zeros(3)])
        va = np.concatenate([np.zeros(3), v[3:]])
        A[:, 6] = -Wt * vl
        A[:, 7] = -Wt * va
        b = Wt * fb
        H = A.T @ A
        g = -A.T @ b
        # slow-down penalty rho * |W v|^2 (1 - s)^2
        nl = float(np.sum((Wt * vl) ** 2))
        na = float(np.sum((Wt * va) ** 2))
        cl = self.rho_scale * nl + 1e-6
        ca = self.rho_scale * na + 1e-6
        H[6, 6] += cl
        g[6] -= cl
        H[7, 7] += ca
        g[7] -= ca
        # damping toward preferred velocity
        Dm = D + self.mu * np.eye(6)
        H[:6, :6] += Dm
        g[:6] -= Dm @ pref
        if self.kappa > 0 and not released:
            H[:6, :6] += self.kappa * np.eye(6)
            g[:6] -= self.kappa * self.qd_prev
        lb, ub = self._bounds(q)
        lo = np.concatenate([lb, [0.0, 0.0]])
        hi = np.concatenate([ub, [1.0, 1.0]])
        C = np.vstack([np.eye(8), -np.eye(8)])
        d = np.concatenate([lo, -hi])
        x, act, ok = solve_qp(H, g, C, d)
        if not ok or not np.all(np.isfinite(x)):
            x = np.clip(x if np.all(np.isfinite(x)) else np.zeros(8), lo, hi)
        x = np.clip(x, lo, hi)
        qd = x[:6]
        s_l, s_a = x[6], x[7]
        qn = np.clip(q + qd * dt, self.lo, self.hi)
        qd = (qn - q) / dt
        self.qd_prev = qd
        if not released:
            self.p_ref = self.p_ref + s_l * v[:3] * dt
            self.R_ref = _rot_exp(s_a * v[3:] * dt) @ self.R_ref
        self.info = dict(s_l=s_l, s_a=s_a, smin=S[-1], gate=gate, act=act)
        return qn


def make_solver(kin, dt, **params):
    return QPServo(kin, dt, **params)
