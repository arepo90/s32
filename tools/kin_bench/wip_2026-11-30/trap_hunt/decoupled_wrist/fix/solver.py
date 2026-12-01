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
                 s_band=0.12, s_tie=2e-3, k_steer=4.0, v_steer=1.45, w_ref=0.15,
                 a_max=20.0, a_dec=25.0, a_brk=8.0, m_lim=0.003, m_elbow=0.12,
                 kappa=1.0, gate_lo=0.6, gate_hi=0.85, n_couple=2, L=0.25,
                 lock_ls=True, lam6=0.02, sig6=0.02,
                 fix_keepout=True, fix_cand=True, fix_gate=True, fix_steer=True,
                 creep_lo=0.45, err_ok=0.35, leak_frac=0.5, leak_rev=False, cross_rad=0.2):
        self.kin, self.dt = kin, dt
        self.beta, self.vmax = beta, np.asarray(kin.vmax, float) * vscale
        self.sig_w_arm, self.sig_floor_arm = sig_w_arm, sig_floor_arm
        self.sig_w_wrist, self.sig_floor_wrist = sig_w_wrist, sig_floor_wrist
        self.s_band, self.s_tie, self.k_steer, self.v_steer, self.w_ref = s_band, s_tie, k_steer, v_steer, w_ref
        self.a_max, self.a_brk, self.m_lim, self.m_elbow = a_max, a_brk, m_lim, m_elbow
        self.gate_lo, self.gate_hi, self.n_couple, self.L = gate_lo, gate_hi, n_couple, L
        self.lock_ls, self.lam6, self.sig6 = lock_ls, lam6, sig6
        self.kappa = kappa
        self.fix_keepout, self.fix_cand, self.fix_gate, self.fix_steer = fix_keepout, fix_cand, fix_gate, fix_steer
        self.cross_rad = cross_rad
        self.creep_lo, self.err_ok, self.leak_frac, self.leak_rev = creep_lo, err_ok, leak_frac, leak_rev
        self.a_dec = max(a_dec, a_max)
        self.lo = np.asarray(kin.lower, float) + m_lim
        self.hi = np.asarray(kin.upper, float) - m_lim
        self._O = [np.array(o, float) for o in kin.origins]
        self._ax = [np.array(a, float) for a in kin.axes]
        self._K = []
        for a in self._ax:
            x, y, z_ = a
            K = np.array([[0.0, -z_, y], [z_, 0.0, -x], [-y, x, 0.0]])
            self._K.append((K, K @ K))
        self.q3s = self._stretch_angle()
        self.qd_prev = np.zeros(6)
        self.dbg = {}
        self._grid = np.linspace(0.0, 1.0, 41)
        self._pinf = np.full(6, np.inf)
        self._ninf = np.full(6, -np.inf)

    # ------------------------------------------------------------------ setup
    def _frames(self, q):
        """Same as ArmKin.frames (T_ee, z[6], p[6]) with precomputed constants (~3x faster)."""
        R = np.eye(3)
        t = np.zeros(3)
        z = np.empty((6, 3))
        p = np.empty((6, 3))
        for i in range(6):
            O = self._O[i]
            t = t + R @ O[:3, 3]
            R = R @ O[:3, :3]
            z[i] = R @ self._ax[i]
            p[i] = t
            K, K2 = self._K[i]
            R = R @ (np.eye(3) + math.sin(q[i]) * K + (1.0 - math.cos(q[i])) * K2)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T, z, p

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
        if self.fix_keepout and abs(q[2] - self.q3s) < self.m_elbow and getattr(self, '_cross_ok', False):
            # FIX-1: started inside the keep-out band and the wrist centre is NOT being pushed outward
            # (radially from J2): J3 may cross q3* to the far keep-out edge instead of being frozen.
            if q[2] <= self.q3s:
                hi[2] = min(hi[2], self.q3s + self.m_elbow)
            else:
                lo[2] = max(lo[2], self.q3s - self.m_elbow)
        elif q[2] <= self.q3s:
            hi[2] = min(hi[2], self.q3s - self.m_elbow)
        else:
            lo[2] = max(lo[2], self.q3s + self.m_elbow)
        dup = hi - q
        dlo = q - lo
        a, dt = self.a_brk, self.dt
        # discrete braking profile: v dt/2 + v^2/(2a) <= d  (stop exactly at the bound at decel a)
        h = 0.5 * dt
        bhi = np.minimum(self.vmax, a * (np.sqrt(h * h + 2.0 * np.maximum(dup, 0.0) / a) - h))
        blo = -np.minimum(self.vmax, a * (np.sqrt(h * h + 2.0 * np.maximum(dlo, 0.0) / a) - h))
        return blo, bhi, lo, hi

    # ----------------------------------------------------- 3x3 sub-problem
    def _solve_sub(self, A, b, vmax, blo, bhi, sig_w, sig_floor, suppress_weak=False):
        """min-norm solve of A x = b (A 3x3) with weak-mode time scaling and SNS locking.
        Returns x (3,), info dict with the affine form x = Op b + c0 (for the coupling solve)."""
        locked = [False, False, False]
        xl = np.zeros(3)
        x = np.zeros(3)
        Op = np.zeros((3, 3))
        smin = None
        key = id(A)
        for _ in range(3):
            free = [j for j in range(3) if not locked[j]]
            if not free:
                x = xl.copy()
                Op = np.zeros((3, 3))
                break
            if len(free) == 3:
                svd = self._svd_cache.get(key)
                if svd is None:
                    svd = np.linalg.svd(A)
                    self._svd_cache[key] = svd
                U, S, Vt = svd
                r = b
            else:
                lk = [j for j in range(3) if locked[j]]
                r = b - A[:, lk] @ xl[lk]
                U, S, Vt = np.linalg.svd(A[:, free], full_matrices=False)
            if smin is None:
                smin = S[-1]
            bU = U.T @ r
            vm = vmax[free]
            g = np.zeros(S.size)
            for i in range(S.size):
                si = S[i]
                if si >= sig_w:
                    g[i] = 1.0 / si
                elif si > sig_floor and not suppress_weak:
                    rate = abs(bU[i]) / si * float(np.max(np.abs(Vt[i]) / vm))
                    g[i] = (1.0 if rate <= self.beta else self.beta / rate) / si
            Opf = (Vt.T * g) @ U.T
            x = xl.copy()
            x[free] = Opf @ r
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
        return x, dict(locked=np.array(locked), smin=smin, Op=Op, c0=c0)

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

    def _bscale(self, qd, blo, bhi):
        s = 1.0
        for j in range(6):
            if qd[j] > bhi[j]:
                s = min(s, max(bhi[j], 0.0) / qd[j])
            elif qd[j] < blo[j]:
                s = min(s, min(blo[j], 0.0) / qd[j])
        return qd * s

    def _vscale(self, qd):
        s = float(np.max(np.abs(qd) / self.vmax))
        return qd / s if s > 1.0 else qd

    def _decoupled(self, ctx, weak, plan, q, z, lo, hi):
        """Decoupled solve with exact (linearised) coupling: the arm is solved for the wc velocity
        implied by the *achieved* angular velocity, so lost wrist components never disturb
        translation. weak=False: exact inverse (only sigma<floor dropped)."""
        Ja, Jwa, Jww, Rx, v, w, vm, blo, bhi = ctx
        sw_a = self.sig_w_arm if weak else self.sig_floor_arm
        sw_w = self.sig_w_wrist if weak else self.sig_floor_wrist
        I3 = np.eye(3)
        w_ach = w.copy()
        override = plan[0] if plan is not None else False
        if override:
            sw_w = self.sig_w_wrist          # steering owns the lost wrist mode: drop it in every variant
        for it in range(max(1, self.n_couple)):
            qa, ia = self._solve_sub(Ja, v + Rx @ w_ach, vm[:3], blo[:3], bhi[:3], sw_a, self.sig_floor_arm)
            om = w - Jwa @ qa
            if plan is None:
                plan = self._steer_plan(q, z[3], z[4], z[5], om, blo, bhi, lo, hi)
                override = plan[0]
            qw, iw = self._solve_sub(Jww, om, vm[3:], blo[3:], bhi[3:], sw_w, self.sig_floor_wrist,
                                     suppress_weak=override)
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
        qa, ia = self._solve_sub(Ja, v + Rx @ w_ach, vm[:3], blo[:3], bhi[:3], sw_a, self.sig_floor_arm)
        om = w - Jwa @ qa
        qw, iw = self._solve_sub(Jww, om, vm[3:], blo[3:], bhi[3:], sw_w, self.sig_floor_wrist,
                                 suppress_weak=override)
        return np.concatenate([qa, qw]), ia, iw, om, plan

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
        if self.fix_steer:
            # FIX-2a: a residual misalignment err only loses sin(err) of the lost-axis command; prefer
            # the shorter swing whenever its err is acceptable instead of a ~2-3 rad swing for err~0.
            ok = [cc for cc in cands if cc[0] <= self.err_ok]
            if ok:
                best = min(ok, key=lambda cc: cc[1] * cc[5])
        if abs(sn) >= self.s_tie:
            dh = 1 if (-c * wn * sn) > 0 else -1     # direction the exact inverse turns J4
            ch = [cc for cc in cands if cc[3] == dh][0]
            if ch[0] <= best[0] + 0.05:
                return False, 0, 0.0, sn, c, n
        d, delta, t = best[3], best[4], best[5]
        return True, d, abs(delta) * t, sn, c, n

    # ------------------------------------------------------------------ step
    def step(self, q, twist):
        q = np.asarray(q, float).reshape(6)
        twist = np.asarray(twist, float).reshape(6)
        try:
            qd_des, blo, bhi = self._qd_des(q, twist)
            if not np.all(np.isfinite(qd_des)):
                raise FloatingPointError('non-finite qd')
        except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError):
            # never propagate a numerical failure to the motors: decelerate to rest
            blo, bhi = self._bounds(q)[:2]
            qd_des = np.zeros(6)
            self.dbg['fallback'] = self.dbg.get('fallback', 0) + 1
        return self._finish(q, qd_des, blo, bhi)

    def _finish(self, q, qd, blo, bhi):
        dt = self.dt
        # final bounds (position braking + vmax), then acceleration limit
        qd = np.minimum(np.maximum(qd, blo), bhi)
        dq = qd - self.qd_prev
        # braking toward rest may use a_dec (> a_max) so a released stick stops quickly (drift)
        a = self.a_dec if float(np.max(np.abs(qd))) < float(np.max(np.abs(self.qd_prev))) else self.a_max
        m = float(np.max(np.abs(dq))) / (a * dt)
        if m > 1.0:
            qd = self.qd_prev + dq / m
        qd = np.minimum(np.maximum(qd, blo), bhi)          # position bounds have the last word
        qn = np.clip(q + qd * dt, self.kin.lower, self.kin.upper)
        self.qd_prev = (qn - q) / dt
        return qn

    def _qd_des(self, q, twist):
        dt = self.dt
        if not np.all(np.isfinite(twist)):
            twist = np.zeros(6)
        v, w = twist[:3], twist[3:]
        T, z, p = self._frames(q)
        pe = T[:3, 3]
        wc = p[4]
        r = pe - wc
        Ja = np.empty((3, 3))
        for i in range(3):
            Ja[:, i] = _cross(z[i], wc - p[i])
        Jwa = z[:3].T
        Jww = z[3:].T
        self._cross_ok = False
        if self.fix_keepout and abs(q[2] - self.q3s) < self.m_elbow:
            u = wc - p[1]
            u = u / max(np.linalg.norm(u), 1e-9)
            vwc = v - _cross(w, r)
            nv = float(np.linalg.norm(vwc))
            self._cross_ok = nv < 1e-9 or float(u @ vwc) <= self.cross_rad * nv
        blo, bhi, lo, hi = self._bounds(q)
        vm = self.vmax
        self._svd_cache = {}

        cmd_n = math.sqrt(float(v @ v) + (self.L ** 2) * float(w @ w))
        qd_main = np.zeros(6)
        steer = np.zeros(6)
        if cmd_n > 1e-9:
            Rx = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
            ctx = (Ja, Jwa, Jww, Rx, v, w, vm, blo, bhi)
            # B: selective -- weak modes individually time-scaled, everything else full speed
            qd_B, ia, iw, om, plan = self._decoupled(ctx, True, None, q, z, lo, hi)
            override, d, drem, sn, c, nvec = plan
            J = np.empty((6, 6))
            for i in range(6):
                J[:3, i] = _cross(z[i], pe - p[i])
                J[3:, i] = z[i]
            Wl = np.array([1.0, 1.0, 1.0, self.L, self.L, self.L])
            ch = np.concatenate([v, self.L * w]) / cmd_n
            locked6 = np.concatenate([ia['locked'], iw['locked']])
            if self.lock_ls and locked6.any():
                # a joint sits on a (braking) position bound: the decoupled split would dump the whole
                # error into one sub-space (e.g. orientation when J5 is pinned). Use the coupled
                # weighted least-squares projection over the free joints instead (best direction).
                qd_C = self._vscale(self._solve_locked6(Wl[:, None] * J, Wl * twist, qd_B, locked6, blo, bhi))
            # A: exact decoupled inverse (only sigma < floor dropped, no locking), uniformly time-scaled
            # to fit vmax AND the braking position bounds -> exact direction, slows into limits (SNS-like)
            ctx_free = (Ja, Jwa, Jww, Rx, v, w, vm, self._ninf, self._pinf)
            qd_A_raw = self._decoupled(ctx_free, False, plan, q, z, lo, hi)[0]
            qd_A = self._bscale(qd_A_raw, blo, bhi)
            if self.lock_ls and locked6.any():
                cands = [qd_A, qd_C]
                override = False
            else:
                cands = [qd_A, self._vscale(qd_B)]
                if self.fix_cand and self.lock_ls:
                    # FIX-4: A was cut by a position bound (bscale) -> also offer the coupled LS over the
                    # free joints, with every joint that sits on a bound pre-locked (SNS).
                    pin = ((qd_A_raw > bhi) & (bhi < vm * 0.999)) | ((qd_A_raw < blo) & (-blo < vm * 0.999))
                    if pin.any():
                        qd_C = self._vscale(self._solve_locked6(Wl[:, None] * J, Wl * twist, qd_B, pin, blo, bhi))
                        cands = [qd_A, self._vscale(qd_B), qd_C]
            # choose the blend (1-mu) A + mu B that moves fastest along the command while keeping
            # the achieved twist within acos(gate_hi) of it; else best-aligned blend, soft-gated.
            G = self._grid
            tA = Wl * (J @ cands[0])
            fam = []
            for X in cands[1:]:
                tX = Wl * (J @ X)
                fam.append(((1.0 - G)[:, None] * tA[None, :] + G[:, None] * tX[None, :]))
            TT = np.vstack(fam)
            GG = np.concatenate([G] * len(fam))
            FI = np.repeat(np.arange(len(fam)), G.size)
            na = np.sqrt(np.einsum('ij,ij->i', TT, TT))
            al = TT @ ch
            cosg = np.where(na > 1e-9 * cmd_n, al / np.maximum(na, 1e-15), 1.0)
            if self.kappa is not None:
                # Pareto selection: maximise progress - kappa * unwanted motion over the blend family
                offn = np.sqrt(np.maximum(na * na - al * al, 0.0))
                score = al - self.kappa * offn
                k = int(np.argmax(score))
                g = 1.0 if score[k] > 0.0 else 0.0
                if g == 0.0 and self.fix_gate:
                    # FIX-3: never deadlock -- creep along the best-aligned blend when it still points
                    # forward (cos >= creep_lo), at a speed that fades to 0 at creep_lo.
                    k = int(np.argmax(cosg))
                    ck = 1.0 / math.sqrt(1.0 + self.kappa ** 2)
                    g = _smoothstep((cosg[k] - self.creep_lo) / max(ck - self.creep_lo, 1e-9))
            else:
                ok = cosg >= self.gate_hi
                if ok.any():
                    k = int(np.argmax(np.where(ok, al, -np.inf)))
                    g = 1.0
                else:
                    k = int(np.argmax(cosg))
                    g = _smoothstep((cosg[k] - self.gate_lo) / max(self.gate_hi - self.gate_lo, 1e-9))
            mu = float(GG[k])
            qd_main = g * ((1.0 - mu) * cands[0] + mu * cands[1 + int(FI[k])])
            qd_main = np.minimum(np.maximum(qd_main, blo), bhi)
            self.dbg.update(gate=g, mu=mu, cos=float(cosg[k]))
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
                if self.fix_steer:
                    # FIX-2b: at sin q5 != 0 the J4/-J6/c pair rotates the tool by ~ qd4 sin q5. Cap that
                    # leak to leak_frac of the commanded weighted speed and never let it reverse progress.
                    ts = Wl * (J @ steer)
                    leak = float(np.linalg.norm(ts))
                    cap = self.leak_frac * cmd_n
                    tm = Wl * (J @ qd_main)
                    along_s = float(ts @ ch)
                    sc = 1.0 if leak <= cap else cap / leak
                    if along_s < 0.0 and self.leak_rev:
                        a_m = max(float(tm @ ch), 0.0)
                        sc = min(sc, a_m / (-along_s) if -along_s > 1e-12 else 1.0)
                    steer = steer * sc
            self.dbg.update(override=override, ia=ia, iw=iw)
        return qd_main + steer, blo, bhi


def make_solver(kin, dt, **params):
    return DecoupledServo(kin, dt, **params)
