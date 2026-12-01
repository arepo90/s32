"""nlp_pose: per-tick trust-region nonlinear IK toward a leashed target pose.

Each 10 ms tick:
  1. integrate the stick twist into a target pose T_ref (base_link);
  2. directional anti-windup leash: the target may lead the current pose only
     ALONG the current command (lead clamped to [0, lead_ticks*|c|*dt]); error
     orthogonal to the command is clamped to a tiny drift-correction budget; on
     stick release the target is re-anchored on the current pose (zero drift);
  3. solve a small bounded NONLINEAR least-squares problem by bounded
     Levenberg-Marquardt (Gauss-Newton steps on the exact residual, each bounded
     linear sub-step solved exactly by an active-set box-QP, `box_lsq`):

        min_{q, s}  (K/n)^2 || W (delta(q) - diag(g) s - perp) ||^2    exact increment residual
                  + gamma^2 sum_i (|g_i|/n)^2 (1 - s_i)^2             missing commanded motion
                  + gamma_t^2 || tie(s) ||^2                          prefer uniform slow-down
                  + mu^2 ||q - q_prev||^2                             minimal motion / LM damping
                  + sum_i w_i^2 (v_i^T (q - q_att))^2                 near-null-space reconfiguration
        s.t.  q in box = joint limits ∩ |q - q_prev| <= vmax dt ∩ accel box
                        ∩ braking curve toward limits ∩ elbow keep-out band   (the trust region)
              s_i in [0, 1] for every commanded twist component i

     delta(q) = W [p(q) - p_prev ; log(R(q) R_prev^T)] is the EXACT pose increment
     (the quantity the benchmark measures from FK), g the leashed goal increment along
     the command, s_i per-axis speed fractions: a commanded axis may be slowed or
     dropped, never reversed; motion on uncommanded axes ("off") costs K.
  4. K is adaptive: a one-shot linear probe asks whether this tick's command is
     achievable exactly if joint SPEED were unlimited (position limits only). If yes
     (pure velocity saturation, e.g. near the shoulder singularity) K -> K_hi: slow
     down, keep direction. If a joint/position limit blocks it, K -> K: accept a
     bounded amount of off motion instead of freezing; a direction cone (beta_lo,
     beta_hi) shrinks the task part of a step that would still be mostly off-axis.
  5. q_att comes from an analytic (Pieper) IK of a LOOKAHEAD pose (current pose
     advanced along the command by `lookahead` seconds; elbow seeded from a
     distance table, wrist closed-form ZYZ). Its attraction acts only along
     right-singular vectors of W J with sigma < sigma0, i.e. exactly the directions
     the tracking term cannot see (J4/J6 counter-rotation at a straight wrist, J2/J3
     at full stretch). That gives a deterministic reconfiguration (swing J4 by
     ~90 deg so a lost wrist axis becomes reachable; bend the elbow from full
     stretch) where the plain per-tick NLP has an exact zero gradient.
"""

import numpy as np

L_CHAR = 0.25


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _axis_R(axis, ang):
    K = _skew(axis)
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def rot_log(R):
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


def rot_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    return _axis_R(w / th, th)


def box_lsq(A, b, lb, ub, max_iter=60):
    """min ||A x - b||^2  s.t. lb <= x <= ub  (primal active-set on the normal
    equations; exact finite termination for these tiny, well-regularised problems).
    Requires lb <= 0 <= ub (x = 0 is the feasible start)."""
    H = A.T @ A
    f = A.T @ b
    n = H.shape[0]
    x = np.zeros(n)
    fixed = lb >= ub            # degenerate (pinned) variables
    x[fixed] = lb[fixed]
    at_lo = np.zeros(n, bool)
    at_hi = np.zeros(n, bool)
    at_lo[fixed] = True
    for _ in range(max_iter):
        B = at_lo | at_hi
        F = ~B
        if np.any(F):
            HF = H[np.ix_(F, F)]
            rhs = f[F] - H[np.ix_(F, B)] @ x[B]
            try:
                xF = np.linalg.solve(HF, rhs)
            except np.linalg.LinAlgError:
                xF = np.linalg.lstsq(HF, rhs, rcond=None)[0]
            cur = x[F]
            lo, hi = lb[F], ub[F]
            if np.all(xF >= lo - 1e-14) and np.all(xF <= hi + 1e-14):
                x[F] = np.clip(xF, lo, hi)
            else:
                d = xF - cur
                with np.errstate(divide='ignore', invalid='ignore'):
                    al = np.where(d < 0, (lo - cur) / d, np.where(d > 0, (hi - cur) / d, np.inf))
                k = int(np.argmin(al))
                a = max(0.0, min(1.0, float(al[k])))
                x[F] = np.clip(cur + a * d, lo, hi)
                idx = np.flatnonzero(F)[k]
                if d[k] < 0:
                    at_lo[idx] = True
                    x[idx] = lb[idx]
                else:
                    at_hi[idx] = True
                    x[idx] = ub[idx]
                continue
        # KKT check on bound variables (pinned ones never released)
        g = H @ x - f
        viol_lo = np.where(at_lo & ~fixed, -g, 0.0)   # at lower bound need g >= 0
        viol_hi = np.where(at_hi & ~fixed, g, 0.0)    # at upper bound need g <= 0
        v = np.maximum(viol_lo, viol_hi)
        k = int(np.argmax(v))
        if v[k] <= 1e-12 * (1.0 + np.abs(f).max()):
            break
        at_lo[k] = at_hi[k] = False
    return x


class _FastKin:
    """Same FK as bench ArmKin (identical maths) but returns everything in one pass."""

    def __init__(self, kin):
        self.R0 = [o[:3, :3].copy() for o in kin.origins]
        self.t0 = [o[:3, 3].copy() for o in kin.origins]
        self.ax = [np.asarray(a, float) for a in kin.axes]
        self.K = [_skew(a) for a in self.ax]
        self.K2 = [k @ k for k in self.K]
        self.R0K = [r @ k for r, k in zip(self.R0, self.K)]
        self.R0K2 = [r @ k for r, k in zip(self.R0, self.K2)]
        self.za = [r @ a for r, a in zip(self.R0, self.ax)]

    def frames(self, q):
        """(R_ee, p_ee, z[6] joint axes, p[6] joint origins, R03) in base_link."""
        R = np.eye(3)
        t = np.zeros(3)
        z = np.empty((6, 3))
        p = np.empty((6, 3))
        R03 = None
        sq, cq = np.sin(q), np.cos(q)
        for i in range(6):
            t = t + R @ self.t0[i]
            p[i] = t
            z[i] = R @ self.za[i]
            R = R @ (self.R0[i] + sq[i] * self.R0K[i] + (1.0 - cq[i]) * self.R0K2[i])
            if i == 2:
                R03 = R
        return R, t, z, p, R03

    @staticmethod
    def jac(t, z, p):
        d = t - p
        J = np.empty((6, 6))
        J[0] = z[:, 1] * d[:, 2] - z[:, 2] * d[:, 1]
        J[1] = z[:, 2] * d[:, 0] - z[:, 0] * d[:, 2]
        J[2] = z[:, 0] * d[:, 1] - z[:, 1] * d[:, 0]
        J[3:] = z.T
        return J


class NLPPose:
    def __init__(self, kin, dt, *, K=1.0, gamma=1.0, gamma_tie=2.0, mu=0.02,
                 lead_ticks=8.0, catchup=0.5, perp_max=1e-3, perp_rate=2e-4,
                 n_iter=2, vel_margin=0.985, a_max=25.0, a_brake=12.0,
                 elbow_margin=0.15, lookahead=0.25, sigma0=0.04, w_att=2.0,
                 n_floor=1e-4, cmd_eps=1e-7, s_floor=1e-3,
                 beta_lo=0.5, beta_hi=1.5, off_free=0.05, conv_tol=2e-3,
                 cone_on_scaled=True, K_hi=5.0, probe_T=0.03,
                 band_release=True, release_min=0.7, release_gain=0.15, release_floor=0.2, null_fwd=False, smooth_band=True):
        self.kin, self.dt = kin, dt
        self.fk = _FastKin(kin)
        self.lower = np.asarray(kin.lower, float)
        self.upper = np.asarray(kin.upper, float)
        self.vlim = np.asarray(kin.vmax, float) * vel_margin
        self.Wd = np.array([1, 1, 1, L_CHAR, L_CHAR, L_CHAR])
        self.K, self.gamma, self.gamma_tie, self.mu = K, gamma, gamma_tie, mu
        self.lead_ticks, self.catchup = lead_ticks, catchup
        self.perp_max, self.perp_rate = perp_max, perp_rate
        self.n_iter, self.a_max, self.a_brake = n_iter, a_max, a_brake
        self.elbow_margin, self.lookahead = elbow_margin, lookahead
        self.sigma0, self.w_att = sigma0, w_att
        self.n_floor, self.cmd_eps, self.s_floor = n_floor, cmd_eps, s_floor
        self.beta_lo, self.beta_hi, self.off_free = beta_lo, beta_hi, off_free
        self.conv_tol = conv_tol
        self.cone_on_scaled = cone_on_scaled
        self.K_hi = K if K_hi is None else K_hi
        self.probe_T = probe_T
        self.band_release, self.release_min, self.release_gain = band_release, release_min, release_gain
        self.null_fwd, self.release_floor = null_fwd, release_floor
        self.smooth_band = smooth_band
        self.qd = np.zeros(6)
        self._band_off = False
        self._init_geometry()
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------ setup
    def _init_geometry(self):
        fk = self.fk
        # elbow stretch angle: maximise |wrist centre - J2 axis point| over q3
        qs = np.linspace(2.5, 3.45, 951)
        best, bd = None, -1
        for q3 in qs:
            R, t, z, p, _ = fk.frames(np.array([0, -1.0, q3, 0, 0, 0]))
            d = np.linalg.norm(p[4] - p[1] - np.dot(p[4] - p[1], z[1]) * z[1])
            if d > bd:
                best, bd = q3, d
        for _ in range(3):  # refine
            lo, hi = best - (qs[1] - qs[0]), best + (qs[1] - qs[0])
            qs = np.linspace(lo, hi, 101)
            vals = []
            for q3 in qs:
                R, t, z, p, _ = fk.frames(np.array([0, -1.0, q3, 0, 0, 0]))
                vals.append(np.linalg.norm(p[4] - p[1] - np.dot(p[4] - p[1], z[1]) * z[1]))
            best = qs[int(np.argmax(vals))]
        self.q3_stretch = float(best)
        # elbow table: distance of the wrist centre from the J2 axis as a function of q3
        # (independent of q1, q2) -> closed-form-like q3 seed for the position IK, which
        # breaks the zero-gradient tie at exact stretch.
        qs3 = np.linspace(self.lower[2], self.upper[2], 1401)
        dd = []
        for q3 in qs3:
            R, t, z, p, _ = fk.frames(np.array([0, -1.0, q3, 0, 0, 0]))
            v = p[4] - p[1]
            dd.append(np.linalg.norm(v - np.dot(v, z[1]) * z[1]))
        self._q3_tab = qs3
        self._d_tab = np.array(dd)
        # wrist ZYZ structure (Pieper): R36 = Rot(f4,q4) Rot(f5,q5) Rot(f6,q6) C
        R4, R5, R6 = fk.R0[3], fk.R0[4], fk.R0[5]
        f4 = R4 @ fk.ax[3]
        f5 = R4 @ R5 @ fk.ax[4]
        self.C = R4 @ R5 @ R6
        f4 /= np.linalg.norm(f4)
        f5 /= np.linalg.norm(f5)
        self.B = np.vstack([np.cross(f5, f4), f5, f4])
        # wrist centre offset in the Link6 frame
        R, t, z, p, _ = fk.frames(np.zeros(6))
        self.w6 = R.T @ (p[4] - t)

    def reset(self, q0):
        q0 = np.asarray(q0, float).copy()
        self.q_out = q0.copy()
        self.qd = np.zeros(6)
        R, t, *_ = self.fk.frames(q0)
        self.R_ref, self.p_ref = R.copy(), t.copy()

    # ------------------------------------------------------------------ helpers
    def _limits_eff(self, q, band=True):
        lo, hi = self.lower.copy(), self.upper.copy()
        if not band:
            return lo, hi
        qs, m = self.q3_stretch, self.elbow_margin
        # FIX A2: the band edge never asks for more than a_brake to stop the elbow (it can be
        # re-engaged while q3 still moves toward stretch after a release).
        v3 = self.qd[2]
        stop_up = (max(v3, 0.0) ** 2) / (2 * self.a_brake) if self.smooth_band else 0.0
        stop_dn = (max(-v3, 0.0) ** 2) / (2 * self.a_brake) if self.smooth_band else 0.0
        if q[2] <= qs - m:
            hi[2] = min(hi[2], max(qs - m, q[2] + stop_up))
        elif q[2] >= qs + m:
            lo[2] = max(lo[2], min(qs + m, q[2] - stop_dn))
        elif q[2] <= qs:     # inside the keep-out band: may only move away from stretch
            hi[2] = min(hi[2], q[2] + stop_up)
        else:
            lo[2] = max(lo[2], q[2] - stop_dn)
        return lo, hi

    def _box(self, q, band=True):
        dt = self.dt
        lo_e, hi_e = self._limits_eff(q, band)
        ab = self.a_brake
        # braking curve: |v| toward a limit <= what can still be stopped at a_brake
        d_up = np.maximum(hi_e - q, 0.0)
        d_dn = np.maximum(q - lo_e, 0.0)
        h = 0.5 * ab * dt
        v_up = -h + np.sqrt(h * h + 2 * ab * d_up)
        v_dn = -h + np.sqrt(h * h + 2 * ab * d_dn)
        v_up = np.minimum(v_up, d_up / dt)
        v_dn = np.minimum(v_dn, d_dn / dt)
        hi = q + np.minimum(self.vlim, v_up) * dt
        lo = q - np.minimum(self.vlim, v_dn) * dt
        hi = np.minimum(hi, self.upper)
        lo = np.maximum(lo, self.lower)
        # acceleration box (lowest priority: clipped into the hard box)
        qp = q + self.qd * dt
        da = self.a_max * dt * dt
        lo_a = np.clip(qp - da, lo, hi)
        hi_a = np.clip(qp + da, lo, hi)
        self._lim_eff = (lo_e, hi_e)
        return lo_a, hi_a

    def _ik(self, R_t, p_t, seed):
        """Pieper IK: Newton on the wrist centre (J1-J3) + closed-form ZYZ wrist.
        Returns the in-limits branch nearest the seed (or the clipped least-bad)."""
        fk = self.fk
        wc_t = p_t + R_t @ self.w6
        q = seed.copy()
        lo_e, hi_e = self._limits_eff(seed, band=not self._band_off)
        # elbow seed from the distance wrist-centre <-> J2 axis (branch of the seed;
        # exactly at stretch the normal (q3 < q3s) branch is chosen deterministically)
        R, t, z, p, _ = fk.frames(q)
        v = wc_t - p[1]
        rho_t = np.linalg.norm(v - np.dot(v, z[1]) * z[1])
        qs = self.q3_stretch
        sel = self._q3_tab <= qs if q[2] <= qs + 1e-9 else self._q3_tab >= qs
        qt, dt_ = self._q3_tab[sel], self._d_tab[sel]
        if dt_.min() <= rho_t <= dt_.max():
            o = np.argsort(dt_)
            q[2] = float(np.clip(np.interp(rho_t, dt_[o], qt[o]), lo_e[2], hi_e[2]))
        for _ in range(4):
            R, t, z, p, R03 = fk.frames(q)
            wc = p[4]
            e = wc_t - wc
            if np.linalg.norm(e) < 1e-6:
                break
            Jw = np.cross(z[:3], wc - p[:3]).T
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(3), e)
            s = np.max(np.abs(dq))
            if s > 0.3:
                dq *= 0.3 / s
            q[:3] = np.clip(q[:3] + dq, lo_e[:3], hi_e[:3])
        R, t, z, p, R03 = fk.frames(q)
        Q = R03.T @ R_t @ self.C.T
        Qp = self.B @ Q @ self.B.T
        sols = []
        if np.hypot(Qp[0, 2], Qp[1, 2]) < 1e-9:
            a = seed[3]
            sgn = 1.0 if Qp[2, 2] > 0 else -1.0
            sols.append(np.array([a, 0.0 if sgn > 0 else np.pi, np.arctan2(Qp[1, 0], Qp[0, 0]) - sgn * a]))
        else:
            for s in (1.0, -1.0):
                b = np.arctan2(s * np.hypot(Qp[0, 2], Qp[1, 2]), Qp[2, 2])
                a = np.arctan2(s * Qp[1, 2], s * Qp[0, 2])
                g = np.arctan2(s * Qp[2, 1], -s * Qp[2, 0])
                sols.append(np.array([a, b, g]))
        best, bc = None, np.inf
        for w in sols:
            # wrap q4/q6 by 2pi to the representative nearest the seed
            w = w.copy()
            for j, k in ((0, 3), (2, 5)):
                w[j] = seed[k] + (w[j] - seed[k] + np.pi) % (2 * np.pi) - np.pi
            cand = np.concatenate([q[:3], w])
            viol = np.sum(np.maximum(self.lower - cand, 0) + np.maximum(cand - self.upper, 0))
            cost = np.sum((cand - seed) ** 2) + 100.0 * viol
            if cost < bc:
                best, bc = cand, cost
        return np.clip(best, self.lower, self.upper)

    # ------------------------------------------------------------------ main
    def step(self, q, twist):
        dt = self.dt
        q = np.asarray(q, float).copy()
        twist = np.asarray(twist, float)
        if np.max(np.abs(q - self.q_out)) > 1e-9:   # someone moved us: resync
            self.reset(q)
        Wd = self.Wd
        R0, t0, z, p, _ = self.fk.frames(q)
        J0 = self.fk.jac(t0, z, p)
        cw = Wd * twist
        nc = float(np.linalg.norm(cw))
        lo, hi = self._box(q)

        # --- 1/2. reference integration + directional anti-windup leash
        self.p_ref = self.p_ref + twist[:3] * dt
        self.R_ref = rot_exp(twist[3:] * dt) @ self.R_ref
        att_rows = None
        Vn = None
        if nc < self.cmd_eps:
            # stick released: re-anchor the target on the current pose (zero drift)
            self.p_ref, self.R_ref = t0.copy(), R0.copy()
            g_vec = np.zeros(6)
            perp = np.zeros(6)
            n = self.n_floor
        else:
            e = Wd * np.concatenate([self.p_ref - t0, rot_log(self.R_ref @ R0.T)])
            ch = cw / nc
            a = float(e @ ch)
            ep = e - a * ch
            a = min(max(a, 0.0), self.lead_ticks * nc * dt)
            npp = float(np.linalg.norm(ep))
            if npp > self.perp_max:
                ep *= self.perp_max / npp
                npp = self.perp_max
            lead = a * ch + ep
            self.p_ref = t0 + lead[:3]
            self.R_ref = rot_exp(lead[3:] / L_CHAR) @ R0
            g = min(a, nc * dt * (1.0 + self.catchup))
            g_vec = g * ch
            perp = ep * (min(npp, self.perp_rate) / npp) if npp > 1e-12 else np.zeros(6)
            n = max(g, self.n_floor)
            # --- 4. near-null-space reconfiguration toward a lookahead IK solution
            if self.w_att > 0:
                U, S, Vt = np.linalg.svd(Wd[:, None] * J0)
                wts = self.w_att * np.clip(1.0 - S / self.sigma0, 0.0, 1.0)
                keep = wts > 0
                if np.any(keep):
                    la = ch * nc * self.lookahead
                    q_la = self._ik(rot_exp(la[3:] / L_CHAR) @ R0, t0 + la[:3], q)
                    q_att = np.clip(q_la, q - self.vlim * dt, q + self.vlim * dt)
                    att_rows = wts[keep, None] * Vt[keep]
                    Vn = Vt[keep]
                    att_rows_rhs0 = att_rows @ q_att

        # --- 3. bounded Levenberg-Marquardt on the exact increment residual
        # --- position-block probe: is this tick's (per-axis scaled) command achievable
        # exactly if joint SPEED were not the issue (only position limits within a
        # probe horizon)? Speed-limited -> stay strict (slow down, no off motion);
        # position-blocked -> relax towards K (allow bounded off motion instead of freezing).
        K = self.K
        f_pos = 1.0
        # only commanded components get a scale variable (smaller QP)
        ag = np.abs(g_vec)
        idx = np.flatnonzero(ag > 1e-9 * max(ag.max(), 1e-300)) if n > self.n_floor else np.zeros(0, int)
        m = len(idx)
        Gc = np.zeros((6, m))
        Gc[idx, np.arange(m)] = g_vec[idx]
        gw = self.gamma * ag[idx] / n
        WJ0 = Wd[:, None] * J0
        if self.K_hi > self.K and m:
            Kh = self.K_hi / n

            def probe(lo_e, hi_e):
                pr = self.vlim * self.probe_T
                lo_p = np.minimum(np.maximum(lo_e, q - pr), q) - q
                hi_p = np.maximum(np.minimum(hi_e, q + pr), q) - q
                Ap = np.zeros((6 + m, 6 + m))
                Ap[:6, :6] = Kh * WJ0
                Ap[:6, 6:] = -Kh * Gc
                Ap[6:, 6:] = np.diag(gw)
                bp = np.concatenate([Kh * perp, gw])
                xp = box_lsq(Ap, bp, np.concatenate([lo_p, np.zeros(m)]), np.concatenate([hi_p, np.ones(m)]))
                return float(ag[idx] @ xp[6:] / ag[idx].sum())
            f_pos = probe(*self._lim_eff)
            # FIX A: the elbow keep-out band is a synthetic limit. If it is what blocks this
            # command (the URDF limits alone would allow it), release it for this tick so
            # the elbow may approach / cross stretch instead of freezing.
            self._band_off = False
            if self.band_release and f_pos < self.release_min:
                f_free = probe(self.lower, self.upper)
                if f_free >= max(self.release_floor, f_pos + self.release_gain):
                    self._band_off = True
                    f_pos = f_free
                    lo, hi = self._box(q, band=False)
            K = self.K + (self.K_hi - self.K) * f_pos
        Kn = K / n
        tie = None
        if self.gamma_tie > 0 and m > 1:
            wt = ag[idx] / n
            M = np.eye(m) - np.outer(np.ones(m), wt / wt.sum())
            tie = self.gamma_tie * (wt[:, None] * M)
        na = 0 if att_rows is None else att_rows.shape[0]
        nv = 6 + m
        nr = 6 + m + (m if tie is not None else 0) + 6 + na
        A = np.zeros((nr, nv))
        b = np.zeros(nr)
        A[0:6, 6:] = -Kn * Gc
        A[6:6 + m, 6:] = np.diag(gw)
        r = 6 + m
        if tie is not None:
            A[r:r + m, 6:] = tie
            r_tie = r
            r += m
        A[r:r + 6, :6] = self.mu * np.eye(6)
        r_mu = r
        r += 6
        if na:
            A[r:r + na, :6] = att_rows
            r_att = r
        qk = q.copy()
        sc = np.ones(m)
        Jk = J0
        delta = np.zeros(6)
        tol = self.conv_tol * n
        for it in range(self.n_iter):
            rho = delta - Gc @ sc - perp
            A[0:6, :6] = Kn * (Wd[:, None] * Jk)
            b[0:6] = -Kn * rho
            b[6:6 + m] = gw * (1 - sc)
            if tie is not None:
                b[r_tie:r_tie + m] = -tie @ sc
            b[r_mu:r_mu + 6] = self.mu * (q - qk)
            if na:
                b[r_att:r_att + na] = att_rows_rhs0 - att_rows @ qk
            lb = np.concatenate([lo - qk, -sc])
            ub = np.concatenate([hi - qk, 1 - sc])
            x = box_lsq(A, b, lb, np.maximum(ub, lb))
            qk = np.clip(qk + x[:6], lo, hi)
            sc = np.clip(sc + x[6:], 0, 1)
            Rk, tk, zk, pk, _ = self.fk.frames(qk)
            delta = Wd * np.concatenate([tk - t0, rot_log(Rk @ R0.T)])
            # converged when the exact increment matches the linear prediction
            pred = rho + Wd * (Jk @ x[:6]) - Gc @ x[6:]
            if np.max(np.abs((delta - Gc @ sc - perp) - pred)) < tol:
                break
            Jk = self.fk.jac(tk, zk, pk)
        s = np.ones(6)
        s[idx] = sc

        # --- 5. direction-quality cone: if the best compromise still moves mostly
        #        off the commanded direction, shrink the step toward "no motion".
        w_cone = 1.0
        beta = 0.0
        if n > self.n_floor and self.beta_hi > 0:
            a_vec = g_vec * s if self.cone_on_scaled else g_vec
            gh = a_vec / max(np.linalg.norm(a_vec), 1e-15)
            along = float(delta @ gh)
            off = float(np.linalg.norm(delta - along * gh)) - self.off_free * n
            beta = 0.0 if off <= 0 else (off / along if along > 1e-9 * n else np.inf)
            if beta > self.beta_lo:
                w_cone = float(np.clip((self.beta_hi - beta) / (self.beta_hi - self.beta_lo), 0.0, 1.0))
                q_min = np.clip(q, lo, hi)
                dq = qk - q_min
                # keep the near-null-space (reconfiguration) part of the step; it
                # barely moves the EE and is what unlocks a lost direction
                dq_null = Vn.T @ (Vn @ dq) if Vn is not None else np.zeros(6)
                if self.null_fwd and Vn is not None:
                    # FIX B: the sigma<sigma0 subspace is only NEAR-null; its EE motion can be
                    # a sizeable backward step at a limit. Keep it only if it does not reverse.
                    a_null = float((Wd * (J0 @ dq_null)) @ gh)
                    if a_null < 0.0:
                        dq_null = np.zeros(6)
                qk = np.clip(q_min + dq_null + w_cone * (dq - dq_null), lo, hi)
        q_next = np.clip(qk, self.lower, self.upper)
        self.qd = (q_next - q) / dt
        self.q_out = q_next.copy()
        sl = float(np.dot(np.abs(g_vec[:3]), s[:3]) / max(np.abs(g_vec[:3]).sum(), 1e-12))
        sa = float(np.dot(np.abs(g_vec[3:]), s[3:]) / max(np.abs(g_vec[3:]).sum(), 1e-12))
        self.last = dict(sl=sl, sa=sa, n=n, cone=w_cone, att=float(na), fpos=f_pos, beta=beta)
        return q_next


def make_solver(kin, dt, **params):
    return NLPPose(kin, dt, **params)
