"""decoupled_wrist: kinematically decoupled Cartesian velocity servo for the dicerox 6R arm.

Spherical wrist => the twist of the wrist centre (wc) depends on J1-3 only:

    v_wc = v - w x (p_ee - p_wc)                 (EE linear velocity -> wc velocity)
    Ja qd_a = v_wc                               (3x3 position sub-problem, J1-3)
    w_arm = [z1 z2 z3] qd_a                      (angular velocity the arm drags along)
    Jw qd_w = w - w_arm,  Jw = [a4 a5 a6]        (3x3 orientation sub-problem, J4-6)

Each sub-problem gets its own singularity treatment (see NOTES.md):
  * per-mode "weak" time-scaling: a mode with sigma < sig_w is followed exactly (same
    direction) but only as fast as beta*vmax allows -- it slows, it never bends;
  * SNS-style locking of a joint that would cross a (braking) position bound, re-solve
    with the remaining columns;
  * elbow branch keep-out: q3 is never allowed within m_elbow of the stretch angle q3*;
  * wrist: limit-aware deterministic J4 steering when J5 ~ 0 and the commanded
    rotation lies along the lost axis n = a4 x a5;
  * coupling loop: the arm is re-solved with the *achieved* angular velocity so a lost
    wrist component never disturbs translation;
  * uniform (direction-preserving) velocity scaling, a direction-fidelity gate, and an
    acceleration limiter for smooth joint commands.
"""

import math

import numpy as np


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class DecoupledServo:
    def __init__(self, kin, dt, beta=0.95, vscale=0.98,
                 sig_w_arm=0.05, sig_floor_arm=1e-4,
                 sig_w_wrist=0.3, sig_floor_wrist=1e-3,
                 s_band=0.25, s_tie=2e-3, k_steer=4.0, v_steer=1.45, w_ref=0.15,
                 a_max=25.0, a_brk=8.0, m_lim=0.003, m_elbow=0.12,
                 gate_lo=0.5, gate_hi=0.8, n_couple=2, L=0.25, lock_ls=True, lam6=0.02, sig6=0.02):
        self.kin, self.dt = kin, dt
        self.beta, self.vmax = beta, np.asarray(kin.vmax, float) * vscale
        self.sig_w_arm, self.sig_floor_arm = sig_w_arm, sig_floor_arm
        self.sig_w_wrist, self.sig_floor_wrist = sig_w_wrist, sig_floor_wrist
        self.s_band, self.s_tie, self.k_steer, self.v_steer, self.w_ref = s_band, s_tie, k_steer, v_steer, w_ref
        self.a_max, self.a_brk, self.m_lim, self.m_elbow = a_max, a_brk, m_lim, m_elbow
        self.gate_lo, self.gate_hi, self.n_couple, self.L = gate_lo, gate_hi, n_couple, L
        self.lock_ls, self.lam6, self.sig6 = lock_ls, lam6, sig6
        self.lo = np.asarray(kin.lower, float) + m_lim
        self.hi = np.asarray(kin.upper, float) - m_lim
        self.q3s = self._stretch_angle()
        self.qd_prev = np.zeros(6)
        self.dbg = {}
        self._grid = np.linspace(0.0, 1.0, 41)

    # ------------------------------------------------------------------ setup
    def _stretch_angle(self):
        """q3 that maximises |wc - J2 origin| (elbow fully stretched), from the URDF."""
        def reach(x):
            _, _, p = self.kin.frames(np.array([0.0, -1.0, x, 0.0, 0.0, 0.0]))
            return np.linalg.norm(p[4] - p[1])
        a, b = 1.5, 3.49
        g = (math.sqrt(5) - 1) / 2
        for _ in range(60):
            c, d = b - g * (b - a), a + g * (b - a)
            if reach(c) > reach(d):
                b = d
            else:
                a = c
        return 0.5 * (a + b)

    def reset(self, q0):
        self.qd_prev = np.zeros(6)

    # --------------------------------------------------------------- bounds
    def _bounds(self, q):
        """Per-joint velocity bounds [blo, bhi] from vmax, braking to position limits,
        and the elbow-branch keep-out band around q3*."""
        lo, hi = self.lo.copy(), self.hi.copy()
        if q[2] <= self.q3s:
            hi[2] = min(hi[2], self.q3s - self.m_elbow)
        else:
            lo[2] = max(lo[2], self.q3s + self.m_elbow)
        dup = hi - q
        dlo = q - lo
        a, dt = self.a_brk, self.dt
        bhi = np.minimum(self.vmax, np.minimum(np.sqrt(2 * a * np.maximum(dup, 0.0)), np.maximum(dup, 0.0) / dt))
        blo = -np.minimum(self.vmax, np.minimum(np.sqrt(2 * a * np.maximum(dlo, 0.0)), np.maximum(dlo, 0.0) / dt))
        return blo, bhi, lo, hi

    # ----------------------------------------------------- 3x3 sub-problem
    def _solve_sub(self, A, b, vmax, blo, bhi, sig_w, sig_floor, suppress_weak=False):
        """min-norm solve of A x = b (A 3x3) with weak-mode time scaling and SNS locking.
        Returns x (3,), info dict."""
        locked = np.zeros(3, bool)
        xl = np.zeros(3)
        x = np.zeros(3)
        Op = np.zeros((3, 3))
        smin = None
        for _ in range(3):
            free = np.flatnonzero(~locked)
            if free.size == 0:
                x = xl.copy()
                break
            r = b - A[:, locked] @ xl[locked]
            U, S, Vt = np.linalg.svd(A[:, free], full_matrices=False)
            if smin is None:
                smin = S[-1]
            Opf = np.zeros((free.size, 3))
            vm = vmax[free]
            for i in range(S.size):
                bi = U[:, i] @ r
                si = S[i]
                vi = Vt[i]
                if si >= sig_w:
                    Opf += np.outer(vi / si, U[:, i])
                elif si > sig_floor and not suppress_weak:
                    rate = abs(bi) / si * np.max(np.abs(vi) / vm)
                    s = 1.0 if rate <= self.beta else self.beta / rate
                    Opf += np.outer(s * vi / si, U[:, i])
            xf = Opf @ r
            x = xl.copy()
            x[free] = xf
            Op = np.zeros((3, 3))
            Op[free] = Opf
            # position-limit violations only (pure speed excess is handled by uniform scaling)
            worst, wj, wv = 0.0, -1, 0.0
            for j in free:
                if x[j] > bhi[j] and bhi[j] < vmax[j] * 0.999:
                    e = x[j] - bhi[j]
                    if e > worst:
                        worst, wj, wv = e, j, bhi[j]
                elif x[j] < blo[j] and -blo[j] < vmax[j] * 0.999:
                    e = blo[j] - x[j]
                    if e > worst:
                        worst, wj, wv = e, j, blo[j]
            if wj < 0:
                break
            locked[wj] = True
            xl[wj] = wv
        # affine form x = Op b + c0 for the final lock set / mode gains
        c0 = x - Op @ b
        return x, dict(locked=locked, smin=smin, Op=Op, c0=c0)

    def _solve_locked6(self, JW, tW, qd0, locked, blo, bhi):
        """Weighted LS  min |JW qd - tW|  over the free joints, locked joints held at their bound
        velocity (SNS style, re-locking any further joint that crosses its position bound)."""
        vm = self.vmax
        locked = locked.copy()
        xl = np.zeros(6)
        for j in np.flatnonzero(locked):
            xl[j] = min(max(qd0[j], blo[j]), bhi[j])
        x = xl.copy()
        for _ in range(3):
            free = np.flatnonzero(~locked)
            if free.size == 0:
                return xl
            r = tW - JW[:, locked] @ xl[locked]
            U, S, Vt = np.linalg.svd(JW[:, free], full_matrices=False)
            lam2 = self.lam6 ** 2
            gains = S / (S * S + lam2 * (S < self.sig6))
            xf = Vt.T @ (gains * (U.T @ r))
            x = xl.copy()
            x[free] = xf
            worst, wj, wv = 0.0, -1, 0.0
            for j in free:
                if x[j] > bhi[j] and bhi[j] < vm[j] * 0.999:
                    if x[j] - bhi[j] > worst:
                        worst, wj, wv = x[j] - bhi[j], j, bhi[j]
                elif x[j] < blo[j] and -blo[j] < vm[j] * 0.999:
                    if blo[j] - x[j] > worst:
                        worst, wj, wv = blo[j] - x[j], j, blo[j]
            if wj < 0:
                break
            locked[wj] = True
            xl[wj] = wv
        return x

    # ------------------------------------------------------- wrist steering
    def _steer_plan(self, q, a4, a5, a6, om, blo, bhi, lo, hi):
        """Decide whether to override the wrist's lost-axis component with explicit J4 steering.
        Returns (override, d, delta_rem) ; d = +1/-1 J4 direction."""
        n = _cross(a4, a5)
        nn = np.linalg.norm(n)
        n = n / nn
        sn = float(a6 @ n)
        c = float(a6 @ a4)
        if abs(sn) >= self.s_band:
            return False, 0, 0.0, sn, c, n
        w4, wn = float(om @ a5), float(om @ n)
        if math.hypot(w4, wn) < 1e-6:
            return False, 0, 0.0, sn, c, n
        phi = math.atan2(wn, w4)              # angle from a5 to omega_perp, measured toward n
        dp = phi % math.pi                    # rotate q4 by +dp aligns a5 with the omega line
        cands = []
        for d, delta in ((1, dp), (-1, dp - math.pi)):
            # fraction of the move that fits J4 and (null-motion) J6 limits
            t = 1.0
            if abs(delta) > 1e-9:
                q4t = q[3] + delta
                if q4t > hi[3]:
                    t = min(t, max(hi[3] - q[3], 0.0) / delta)
                if q4t < lo[3]:
                    t = min(t, max(q[3] - lo[3], 0.0) / -delta)
                d6 = -delta / (c if abs(c) > 0.3 else math.copysign(0.3, c))
                q6t = q[5] + d6
                if q6t > hi[5]:
                    t = min(t, max(hi[5] - q[5], 0.0) / d6)
                if q6t < lo[5]:
                    t = min(t, max(q[5] - lo[5], 0.0) / -d6)
            t = max(t, 0.0)
            err = abs(delta) * (1.0 - t)
            cands.append((round(err, 3), abs(delta), -d, d, delta, t))
        cands.sort()
        best = cands[0]
        if abs(sn) >= self.s_tie:
            dh = 1 if (-c * wn * sn) > 0 else -1     # direction the exact inverse turns J4
            ch = [cc for cc in cands if cc[3] == dh][0]
            if ch[0] <= best[0] + 0.05:
                return False, 0, 0.0, sn, c, n
        d, delta, t = best[3], best[4], best[5]
        return True, d, abs(delta) * t, sn, c, n

    # ------------------------------------------------------------------ step
    def step(self, q, twist):
        q = np.asarray(q, float)
        twist = np.asarray(twist, float)
        dt = self.dt
        if not np.all(np.isfinite(twist)):
            twist = np.zeros(6)
        v, w = twist[:3], twist[3:]
        T, z, p = self.kin.frames(q)
        pe = T[:3, 3]
        wc = p[4]
        r = pe - wc
        Ja = np.empty((3, 3))
        for i in range(3):
            Ja[:, i] = _cross(z[i], wc - p[i])
        Jwa = z[:3].T
        Jww = z[3:].T
        blo, bhi, lo, hi = self._bounds(q)
        vm = self.vmax

        cmd_n = math.sqrt(float(v @ v) + (self.L ** 2) * float(w @ w))
        qd_main = np.zeros(6)
        steer = np.zeros(6)
        if cmd_n > 1e-9:
            w_ach = w.copy()
            override = False
            Rx = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
            I3 = np.eye(3)
            for it in range(max(1, self.n_couple)):
                b_a = v + Rx @ w_ach
                qa, ia = self._solve_sub(Ja, b_a, vm[:3], blo[:3], bhi[:3], self.sig_w_arm, self.sig_floor_arm)
                w_arm = Jwa @ qa
                om = w - w_arm
                if it == 0:
                    ov, d, drem, sn, c, nvec = self._steer_plan(q, z[3], z[4], z[5], om, blo, bhi, lo, hi)
                    override = ov
                qw, iw = self._solve_sub(Jww, om, vm[3:], blo[3:], bhi[3:], self.sig_w_wrist,
                                         self.sig_floor_wrist, suppress_weak=override)
                # exact coupling for the current lock sets / mode gains:
                #   qa = Opa (v + [r]x w_ach) + ca ; qw = Opw (w - Jwa qa) + cw ; w_ach = Jwa qa + Jww qw
                K = Jww @ iw['Op']
                E = I3 - K
                M = Jwa @ ia['Op'] @ Rx
                m0 = Jwa @ (ia['Op'] @ v + ia['c0'])
                Acp = I3 - E @ M
                rhs = E @ m0 + K @ w + Jww @ iw['c0']
                if abs(np.linalg.det(Acp)) > 0.05:
                    w_ach = np.linalg.solve(Acp, rhs)
                else:
                    w_ach = np.linalg.solve(Acp.T @ Acp + 0.05 * I3, Acp.T @ rhs)
            # final consistent solve (lock sets / bounds re-checked with the coupled w_ach)
            qa, ia = self._solve_sub(Ja, v + Rx @ w_ach, vm[:3], blo[:3], bhi[:3], self.sig_w_arm, self.sig_floor_arm)
            om = w - Jwa @ qa
            qw, iw = self._solve_sub(Jww, om, vm[3:], blo[3:], bhi[3:], self.sig_w_wrist,
                                     self.sig_floor_wrist, suppress_weak=override)
            qd_main = np.concatenate([qa, qw])
            J = np.empty((6, 6))
            for i in range(6):
                J[:3, i] = _cross(z[i], pe - p[i])
                J[3:, i] = z[i]
            Wl = np.array([1.0, 1.0, 1.0, self.L, self.L, self.L])
            locked6 = np.concatenate([ia['locked'], iw['locked']])
            if self.lock_ls and locked6.any():
                # a joint sits on a (braking) position bound: the decoupled split would dump the whole
                # error into one sub-space (e.g. orientation when J5 is pinned). Use the coupled
                # weighted least-squares projection over the free joints instead (best direction).
                qd_s = self._solve_locked6(Wl[:, None] * J, Wl * twist, qd_main, locked6, blo, bhi)
                qd_w = np.zeros(6)
                qd_main = qd_s
                override = False
            else:
                # strong-only solution (weak modes of both sub-problems suppressed)
                qa_s, _ = self._solve_sub(Ja, v + Rx @ w_ach, vm[:3], blo[:3], bhi[:3], self.sig_w_arm,
                                          self.sig_floor_arm, suppress_weak=True)
                qw_s, _ = self._solve_sub(Jww, w - Jwa @ qa_s, vm[3:], blo[3:], bhi[3:], self.sig_w_wrist,
                                          self.sig_floor_wrist, suppress_weak=True)
                qd_s = np.concatenate([qa_s, qw_s])
                qd_w = qd_main - qd_s
            # direction-fidelity gate: scale the strong part by g so that the achieved twist
            # g*t_s + t_w stays within gate_hi alignment of the command (weak modes only ever
            # move along lost command components, so they are kept).
            ts = Wl * (J @ qd_s)
            tw_ = Wl * (J @ qd_w)
            ch = np.concatenate([v, self.L * w]) / cmd_n
            G = self._grid
            TA = G[:, None] * ts[None, :] + tw_[None, :]
            na = np.sqrt(np.einsum('ij,ij->i', TA, TA))
            cosg = np.where(na > 1e-9, (TA @ ch) / np.maximum(na, 1e-12), 1.0)
            ok = np.flatnonzero(cosg >= self.gate_hi)
            g1 = float(G[ok[-1]]) if ok.size else 0.0
            g2 = _smoothstep((cosg[-1] - self.gate_lo) / max(self.gate_hi - self.gate_lo, 1e-9))
            g = max(g1, g2)
            gw = 1.0
            if g == 0.0:
                gw = _smoothstep((cosg[0] - self.gate_lo) / max(self.gate_hi - self.gate_lo, 1e-9))
            qd_main = g * qd_s + gw * qd_w
            self.dbg['gate'] = g
            self.dbg.update(qd_s=qd_s, qd_w=qd_w, ts=ts, tw=tw_, cosg=cosg, ch=ch)
            # uniform, direction-preserving speed scaling
            s = float(np.max(np.abs(qd_main) / vm))
            if s > 1.0:
                qd_main /= s
            qd_main = np.minimum(np.maximum(qd_main, blo), bhi)
            # explicit wrist steering (null motion J4 / J6) when the lost axis must be reached
            if override and drem > 1e-4:
                n_lost = abs(float(om @ nvec))
                mag = min(self.v_steer, self.k_steer * drem) * min(1.0, n_lost / self.w_ref)
                y = d * mag
                cc = c if abs(c) > 0.3 else math.copysign(0.3, c)
                dv = np.zeros(6)
                dv[3], dv[5] = 1.0, -1.0 / cc
                # largest t in [0, y] (same sign) keeping qd_main + t dv inside the bounds
                tmax = abs(y)
                for j in (3, 5):
                    sj = dv[j] * np.sign(y)
                    if sj > 0:
                        tmax = min(tmax, max(bhi[j] - qd_main[j], 0.0) / sj)
                    elif sj < 0:
                        tmax = min(tmax, max(qd_main[j] - blo[j], 0.0) / -sj)
                steer = np.sign(y) * tmax * dv
            self.dbg.update(override=override, ia=ia, iw=iw)
        qd = qd_main + steer
        # final bounds (position braking + vmax), then acceleration limit
        qd = np.minimum(np.maximum(qd, blo), bhi)
        dq = qd - self.qd_prev
        m = float(np.max(np.abs(dq))) / (self.a_max * dt)
        if m > 1.0:
            qd = self.qd_prev + dq / m
        qn = np.clip(q + qd * dt, self.kin.lower, self.kin.upper)
        self.qd_prev = (qn - q) / dt
        return qn


def make_solver(kin, dt, **params):
    return DecoupledServo(kin, dt, **params)
