# Trap-fix prototype of the interim null_escape snapshot (see FIX A / B1 / B2).
"""null_escape -- SDLS core + active reconfiguration toward lost directions.

Contract: make_solver(kin, dt, **params) -> obj with reset(q0) and step(q, twist) -> q_next.
See NOTES.md for the math. Summary of one tick:

 1. CLIK reference (integrated command) with a one-sided anti-windup leash
    -> desired weighted task velocity x = W*cmd + K*e.
 2. Weighted SVD  W J = U S V^T.  Modal demands x_i = u_i.x.
 3. Per-mode gain:  sigma >= sigma_e -> exact 1/sigma.
                    sigma <  sigma_e -> SDLS damping, OR, if the OPERATOR command has a
                    large component on u_i ("lost demand"), an ESCAPE: clamped
                    pseudo-inverse gain 1/max(sigma, sigma_floor) along +/-v_i, the sign
                    chosen by a two-sided probe (FK + Jacobian at q +/- s_p v_i):
                    second-order progress along the command, gain in commanded-direction
                    achievability F(q), joint headroom, hysteresis.  A probe that shows
                    retreat (workspace boundary, outward push) disables the escape.
 4. Ratio capping: modes that over-achieve relative to the worst-achieved demanded
    mode are capped at a common ratio rho chosen to maximise along - beta*off,
    so the arm slows down instead of bending its path.
 5. Joint limits: exponential-approach velocity bounds + SNS-style saturation and
    re-solve of the remaining joints; uniform velocity scaling; uniform acceleration blend.
"""

import numpy as np

DEFAULTS = dict(
    L=0.25,            # m, angular weight (same as the benchmark metric)
    sigma_e=0.06,      # below this a mode is "near singular"
    lam_max=0.05,      # SDLS peak damping
    sigma_floor=0.05,  # escape gain = 1/max(sigma, sigma_floor)
    delta0=0.12,       # command-demand fraction on a near-singular mode: escape onset
    delta1=0.30,       # ... full escape
    s_probe=0.10,      # rad, probe step along +/-v_k
    ret_tol=0.004,     # m/rad (weighted) tolerated second-order retreat of a probe
    eps_F=0.02,        # regulariser of the achievability measure F
    dF_tol=0.02,       # probe rejected if achievability F drops more than this
    sig_tol=0.02,      # escape weight -> 0 if d(sigma_k)/ds along the escape is below -sig_tol
    eps_sig=0.01,      # rad, step for that local slope
    head_ratio=1.3,    # headroom tie-break: prefer the side with this much more travel
    h_cap=2.5,         # rad, headroom saturation in the tie-break
    h_min=0.05,        # rad, escape disabled if less travel than this is available
    beta=2.0,          # off-motion penalty in ratio capping (full solve)
    beta_lim=1.5,      # same, in the SNS re-solve after a joint saturates at a limit
    uni_blend=0.03,    # softness of SNS vs uniform-slow-down selection (0 = SNS only)
    mu=0.3,            # softness of the ratio cap (continuity)
    k_pos=4.0,         # 1/s CLIK gains (weighted units)
    k_ori=4.0,
    leash_along=0.1,   # weighted m: max catch-up error along the command
    leash_perp=0.003,  # weighted m: max perpendicular error kept
    catchup_frac=0.5,  # catch-up along the command limited to this fraction of |cmd|
    c_ref=0.05,        # weighted m/s: CLIK gain fades in below this command magnitude
    k_lim=6.0,         # 1/s exponential approach to joint limits
    lim_margin=1e-4,   # rad
    v_frac=0.98,       # fraction of vmax used
    lp_alpha=1.0,      # output low-pass weight on the new velocity (1 = off)
    a_max=25.0,        # rad/s^2 uniform acceleration blend
    # --- trap fixes (0 / False restores the interim behaviour)
    prog_eps=3e-4,     # FIX B1: escape sign decided by probe progress if the difference exceeds
    prog_rel=0.3,      #   max(prog_eps, prog_rel*max|prog|) (was: the absolute ret_tol = 0.004)
    stall_ticks=0,     # FIX B2: an escape that yields < stall_frac along-progress for this many
    stall_frac=0.05,   #   ticks is banned for the rest of the key press (0 = off)
    beta_creep=3.0,    # FIX A: after SNS saturation, creep along the best remaining direction,
                       #   scaled by the weighted-LSQ optimum t* = a/(a^2 + beta^2 o^2) (0 = off)
    creep_lam=0.01,    #   SDLS peak damping used for the creep direction
    creep_blend=0.02,  #   softness of the creep vs interim-choice selection
)


def _rot_log(R):
    c = (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5
    c = min(1.0, max(-1.0, c))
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


def _rot_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _sstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


class FastKin:
    """Same kinematics as bench/kin.py (all joint axes are +/-z), ~4x faster."""

    def __init__(self, kin):
        self.Ro = [np.array(O[:3, :3]) for O in kin.origins]
        self.po = [np.array(O[:3, 3]) for O in kin.origins]
        self.sg = []
        for a in kin.axes:
            assert abs(abs(a[2]) - 1.0) < 1e-9, 'FastKin assumes +/-z joint axes'
            self.sg.append(float(np.sign(a[2])))

    def fkj(self, q):
        R = np.eye(3)
        p = np.zeros(3)
        z = np.empty((6, 3))
        P = np.empty((6, 3))
        for i in range(6):
            p = p + R @ self.po[i]
            R = R @ self.Ro[i]
            z[i] = self.sg[i] * R[:, 2]
            P[i] = p
            a = self.sg[i] * q[i]
            c, s = np.cos(a), np.sin(a)
            c0 = R[:, 0].copy()
            R = R.copy()
            R[:, 0] = c * c0 + s * R[:, 1]
            R[:, 1] = -s * c0 + c * R[:, 1]
        J = np.empty((6, 6))
        J[:3] = np.cross(z, p - P).T
        J[3:] = z.T
        return R, p, J


class NullEscape:
    def __init__(self, kin, dt, **params):
        self.kin, self.dt = kin, dt
        p = dict(DEFAULTS)
        unknown = set(params) - set(p)
        if unknown:
            raise ValueError(f'unknown params {unknown}')
        p.update(params)
        self.p = p
        self.fk = FastKin(kin)
        self.W = np.array([1, 1, 1, p['L'], p['L'], p['L']], float)
        self.lo_q = kin.lower + p['lim_margin']
        self.hi_q = kin.upper - p['lim_margin']
        self.vmax = kin.vmax * p['v_frac']
        self._rho_grid = np.linspace(0.0, 1.0, 101)
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------ state
    def reset(self, q0):
        self.ref = None          # (p_ref, R_ref)
        self.qd_prev = np.zeros(6)
        self.esc_prev = None     # last escape direction (unit joint vector)
        self.esc_bans = []       # escape directions that stalled during this key press
        self.stall = 0
        self.info = {}

    # ------------------------------------------------------------- helpers
    def _bounds(self, q):
        p = self.p
        hu = np.maximum(self.hi_q - q, 0.0)
        hl = np.maximum(q - self.lo_q, 0.0)
        hi = np.minimum(self.vmax, np.minimum(p['k_lim'] * hu, hu / self.dt))
        lo = -np.minimum(self.vmax, np.minimum(p['k_lim'] * hl, hl / self.dt))
        return lo, hi

    def _F(self, U, S, ch):
        """Fraction of the commanded direction inside the well-conditioned range."""
        a = U.T @ ch
        s2 = S * S
        return float(np.sum(a[:len(S)] ** 2 * s2 / (s2 + self.p['eps_F'] ** 2)))

    def _headroom(self, q, d):
        # joints with a negligible share of the direction are ignored: if they sit on a
        # limit the SNS stage simply saturates them
        h = self.p['h_cap'] * 4
        for i in range(6):
            if d[i] > 0.05:
                h = min(h, (self.hi_q[i] - q[i]) / d[i])
            elif d[i] < -0.05:
                h = min(h, (self.lo_q[i] - q[i]) / d[i])
        return max(h, 0.0)

    def _probe(self, q, v, ch, R0, p0, F0, k, S0, uk):
        """Two-sided probe along +/-v. Returns (direction d, weight in [0,1])."""
        P = self.p
        sp = P['s_probe']
        c = []
        for s in (1.0, -1.0):
            d = s * v
            head = self._headroom(q, d)
            qp = q + sp * d
            Rp, pp, Jp = self.fk.fkj(qp)
            dx = np.concatenate([pp - p0, P['L'] * _rot_log(Rp @ R0.T)])
            al = float(dx @ ch)
            prog = al / sp
            Up, Sp, _ = np.linalg.svd(self.W[:, None] * Jp)
            dF = self._F(Up, Sp, ch) - F0
            w = _sstep((prog + P['ret_tol']) / P['ret_tol']) * _sstep(head / P['h_min'] - 1.0)
            if dF < -P['dF_tol']:
                w = 0.0
            for b in self.esc_bans:
                if float(d @ b) > 0.7:
                    w = 0.0
            # an escape must not drive the arm deeper into the singularity it escapes:
            # the k-th singular value may not drop. Approaching a boundary singularity
            # (e.g. pushing outward to the fully-stretched elbow) is left to the damped
            # normal solve -> no chattering across the stretched configuration.
            # local slope (first-order, eps step) so the test cannot jump across the
            # singular configuration the way a finite probe step would
            _, _, Je = self.fk.fkj(q + P['eps_sig'] * d)
            slope = (abs(float(uk @ ((self.W[:, None] * Je) @ v))) - S0[k]) / P['eps_sig']
            w *= _sstep(1.0 + slope / P['sig_tol'])
            prev = float(d @ self.esc_prev) if self.esc_prev is not None else 0.0
            c.append(dict(d=d, w=w, prog=prog, head=min(head, P['h_cap']), dF=dF, prev=prev))
        self.info.setdefault('probes', []).append(c)
        A, B = c
        ok = [x for x in c if x['w'] > 0]
        if not ok:
            return None, 0.0
        if len(ok) == 1:
            pick = ok[0]
        else:
            # lexicographic, deterministic decision with hysteresis
            if A['prev'] > 0.5 or B['prev'] > 0.5:
                keep, other = (A, B) if A['prev'] > B['prev'] else (B, A)
                thr = max(2 * P['prog_eps'], 0.5 * max(abs(A['prog']), abs(B['prog'])))
                pick = other if other['prog'] - keep['prog'] > thr else keep
            elif abs(A['prog'] - B['prog']) > max(P['prog_eps'], P['prog_rel'] * max(abs(A['prog']), abs(B['prog']))):
                pick = A if A['prog'] > B['prog'] else B
            elif max(A['head'], B['head']) > P['head_ratio'] * min(A['head'], B['head']):  # limits
                pick = A if A['head'] > B['head'] else B
            elif abs(A['dF'] - B['dF']) > 1e-4:                       # achievability gain
                pick = A if A['dF'] > B['dF'] else B
            else:                                                      # canonical sign
                j = int(np.argmax(np.abs(v)))
                pick = A if A['d'][j] > 0 else B
        return pick['d'], pick['w']

    def _modal(self, Jw, x, c, cn, escape, q, R0, p0, beta):
        """Per-mode gains + ratio capping. Jw: 6 x m. Returns qd (m,)."""
        P = self.p
        m = Jw.shape[1]
        U, S, Vt = np.linalg.svd(Jw, full_matrices=True)
        xi = U.T @ x
        ci = U.T @ c
        r_d = np.zeros(6)       # achieved fraction of each modal demand: cappable part
        r_e = np.zeros(6)       # ... escape part (never capped: it is the reconfiguration)
        c_d = np.zeros(6)       # coefficient along dirs[i]: cappable part
        c_e = np.zeros(6)       # coefficient along dirs[i]: escape part
        dirs = [Vt[i] for i in range(m)]
        F0 = None
        esc_used = None
        for i in range(m):
            sig = S[i]
            if sig >= P['sigma_e']:
                c_d[i] = xi[i] / sig
                r_d[i] = 1.0
                continue
            lam2 = P['lam_max'] ** 2 * (1.0 - (sig / P['sigma_e']) ** 2)
            gd = sig / (sig * sig + lam2)
            w = 0.0
            if escape and cn > 1e-9:
                dem = abs(ci[i]) / cn
                wd = _sstep((dem - P['delta0']) / (P['delta1'] - P['delta0']))
                if wd > 0:
                    if F0 is None:
                        F0 = self._F(U[:, :m], S, c / cn)
                    d, wa = self._probe(q, Vt[i], c / cn, R0, p0, F0, i, S, U[:, i])
                    if d is not None:
                        # fade the escape in between sigma_e and sigma_floor so the gain is
                        # continuous where a mode enters the near-singular band
                        ws = _sstep((P['sigma_e'] - sig) / (P['sigma_e'] - P['sigma_floor']))
                        w = wd * wa * ws
                        if w > 0:
                            dirs[i] = d
                            esc_used = d
            if w > 0:
                # d = +/- v_i ; J d = s*sig*u_i with s = d.v_i
                s = float(np.sign(dirs[i] @ Vt[i]))
                sx = 1.0 if xi[i] >= 0 else -1.0
                ge = 1.0 / max(sig, P['sigma_floor'])
                fade = min(1.0, cn / P['c_ref'])      # escape fades quadratically at release
                c_d[i] = (1 - w) * xi[i] * gd * s      # damped part, expressed along d
                r_d[i] = sig * (1 - w) * gd
                c_e[i] = w * abs(xi[i]) * ge * fade    # clamped-pinv escape along d
                r_e[i] = sig * s * sx * w * ge * fade
                self.info['esc_agree'] = bool(s * sx > 0)
                self.info['esc_sig'] = float(sig)
            else:
                c_d[i] = xi[i] * gd
                r_d[i] = sig * gd
        # ratio capping across modes (residual modes i >= m have r = 0): every mode's
        # cappable part is limited so that its total achieved ratio does not exceed rho
        d2 = xi * xi
        xn2 = float(d2.sum())
        if xn2 > 1e-16:
            # maximise  [along(rho) - beta*off(rho)]/along(1) - mu*(1-rho)^2
            # normalised by the uncapped along so the decision depends on the off/along
            # RATIO (scale-free); the quadratic term makes rho continuous in the configuration
            rho = self._rho_grid
            room = np.maximum(rho[:, None] - r_e[None, :], 0.0)
            rr = r_e[None, :] + np.minimum(r_d[None, :], room)
            al = (rr @ d2) / xn2
            y2 = (rr * rr) @ d2 / xn2
            off = np.sqrt(np.maximum(y2 - al * al, 0.0))
            Jv = (al - beta * off) / max(al[-1], 1e-3) - P['mu'] * (1.0 - rho) ** 2
            best_rho = float(rho[int(np.argmax(Jv))])
            for i in range(m):
                if r_d[i] > 1e-12:
                    keep = min(r_d[i], max(best_rho - r_e[i], 0.0))
                    c_d[i] *= keep / r_d[i]
            self.info['rho'] = best_rho
        qd = np.zeros(m)
        qe = np.zeros(m)          # escape (reconfiguration) part, kept through the SNS re-solve
        for i in range(m):
            qd += (c_d[i] + c_e[i]) * dirs[i]
            qe += c_e[i] * dirs[i]
        self.esc_qd = qe
        return qd, esc_used

    def _creep(self, qd, q, x, Jw, lo, hi, qe):
        """FIX A. Joint-limit SNS re-solve WITHOUT the along-vs-off ratio cap (beta=0, rho=1),
        then scaled along that ray by the weighted-LSQ optimum t* = a/(a^2 + bc^2 o^2) (clipped to
        [0, 1]). Picked over the interim result if it has a lower cost (a-1)^2 + bc^2 o^2.
        Lets the arm slide slowly along a limit (and so reconfigure) instead of freezing when
        the best remaining direction is more than atan(1/beta_lim) off the command."""
        P = self.p
        bc = P['beta_creep']
        lam0 = P['lam_max']
        P['lam_max'] = P['creep_lam']
        try:
            v = self._sns(qd_full=self._last_full.copy(), qe=qe, x=x, Jw=Jw, lo=lo, hi=hi, beta=0.0, q=q)
        finally:
            P['lam_max'] = lam0
        xn = float(np.linalg.norm(x)) + 1e-12
        xh = x / xn

        def ao(u):
            y = Jw @ u
            a = float(y @ xh)
            return a / xn, float(np.linalg.norm(y - a * xh)) / xn
        a, o = ao(v)
        if a <= 0:
            return qd
        t = min(1.0, a / (a * a + bc * bc * o * o))
        cand = t * v
        a1, o1 = ao(qd)
        f0 = (a1 - 1) ** 2 + bc * bc * o1 * o1
        f1 = (t * a - 1) ** 2 + bc * bc * (t * o) ** 2
        # only ever ADD along-progress over the interim choice (never trade it for less off)
        gain = t * a - a1
        w = 1.0 / (1.0 + np.exp(-(f0 - f1) / P['creep_blend'])) * _sstep(gain / 0.05)
        self.info['creep_w'] = w
        return np.minimum(np.maximum(w * cand + (1 - w) * qd, lo), hi)

    def _sns(self, qd_full, qe, x, Jw, lo, hi, beta, q):
        P = self.p
        qd = qd_full
        c, cn = self._c, self._cn
        sat = np.zeros(6, bool)
        for _ in range(6):
            exc = np.maximum(qd - hi, lo - qd)
            exc[sat] = 0.0
            if np.max(exc) <= 1e-12:
                break
            j = int(np.argmax(exc))
            sat[j] = True
            qd[j] = min(max(qd[j], lo[j]), hi[j])
            free = ~sat
            if not np.any(free):
                break
            qef = qe[free]
            rhs = x - Jw[:, sat] @ qd[sat] - Jw[:, free] @ qef
            qf, _ = self._modal(Jw[:, free], rhs, c, cn, False, q, None, None, beta)
            qf = qf + qef
            sf = float(np.max(np.abs(qf) / self.vmax[free]))
            if sf > 1.0:
                qf /= sf
            qd[free] = qf
        return np.minimum(np.maximum(qd, lo), hi)

    # ------------------------------------------------------------------ step
    def step(self, q, twist):
        P = self.p
        q = np.asarray(q, float).copy()
        twist = np.asarray(twist, float)
        if not np.all(np.isfinite(twist)) or np.linalg.norm(twist) < 1e-12:
            self.ref = None
            self.qd_prev[:] = 0.0
            return np.clip(q, self.kin.lower, self.kin.upper)
        dt = self.dt
        R0, p0, J = self.fk.fkj(q)
        # ---- CLIK reference with one-sided anti-windup leash
        if self.ref is None:
            self.ref = (p0.copy(), R0.copy())
        pr, Rr = self.ref
        e = np.concatenate([pr - p0, _rot_log(Rr @ R0.T)])
        W = self.W
        c = W * twist
        cn = float(np.linalg.norm(c))
        ch = c / cn
        ew = W * e
        al = float(ew @ ch)
        al = min(max(al, 0.0), P['leash_along'])
        perp = ew - float(ew @ ch) * ch
        pn = float(np.linalg.norm(perp))
        if pn > P['leash_perp']:
            perp *= P['leash_perp'] / pn
        ew = al * ch + perp
        e = ew / W
        # advance the (leashed) reference by this tick's command
        self.ref = (p0 + e[:3] + twist[:3] * dt, _rot_exp(twist[3:] * dt) @ _rot_exp(e[3:]) @ R0)
        K = np.array([P['k_pos']] * 3 + [P['k_ori']] * 3)
        # corrections fade out with the stick so the output is ~linear in the command
        # near release (smooth stop, zero drift once the stick is centred)
        corr = K * ew * min(1.0, cn / P['c_ref'])
        ca = float(corr @ ch)
        if ca > P['catchup_frac'] * cn:          # cap the catch-up surge along the command
            corr -= (ca - P['catchup_frac'] * cn) * ch
        x = c + corr
        Jw = W[:, None] * J
        # ---- full solve with escape
        qd, esc = self._modal(Jw, x, c, cn, True, q, R0, p0, P['beta'])
        qe = self.esc_qd.copy()
        self.esc_prev = esc if esc is not None else None
        self.info['esc'] = esc is not None
        # ---- uniform velocity scaling
        s = float(np.max(np.abs(qd) / self.vmax))
        if s > 1.0:
            qd /= s
            qe /= s
            x = x / s
        # ---- SNS-style joint-limit saturation
        lo, hi = self._bounds(q)
        # alternative: uniform (direction-preserving) slow-down of the main motion; the
        # escape self-motion is kept (it changes the configuration, not the EE path)
        qm = qd - qe
        su = 1.0
        for j in range(6):
            if qm[j] > 1e-12:
                su = min(su, (hi[j] - qe[j]) / qm[j])
            elif qm[j] < -1e-12:
                su = min(su, (lo[j] - qe[j]) / qm[j])
        qd_uni = np.minimum(np.maximum(qe + max(su, 0.0) * qm, lo), hi)
        self._last_full, self._c, self._cn = qd.copy(), c, cn
        sat = np.zeros(6, bool)
        for _ in range(6):
            free = ~sat
            exc = np.maximum(qd - hi, lo - qd)
            exc[sat] = 0.0
            if np.max(exc) <= 1e-12:
                break
            j = int(np.argmax(exc))
            sat[j] = True
            self.info['sat'] = int(sat.sum())
            qd[j] = min(max(qd[j], lo[j]), hi[j])
            free = ~sat
            if not np.any(free):
                break
            # keep the escape self-motion on the free joints, re-solve the rest
            qef = qe[free]
            rhs = x - Jw[:, sat] @ qd[sat] - Jw[:, free] @ qef
            qf, _ = self._modal(Jw[:, free], rhs, c, cn, False, q, R0, p0, P['beta_lim'])
            qf = qf + qef
            sf = float(np.max(np.abs(qf) / self.vmax[free]))
            if sf > 1.0:
                qf /= sf
            qd[free] = qf
        qd = np.minimum(np.maximum(qd, lo), hi)
        if np.any(sat) and P['uni_blend'] > 0:
            # pick (smoothly) between SNS re-solve and uniform slow-down by along - beta*off
            xn = float(np.linalg.norm(x)) + 1e-12
            xh = x / xn

            def score(v):
                y = Jw @ v
                a = float(y @ xh)
                return (a - P['beta_lim'] * float(np.linalg.norm(y - a * xh))) / xn
            d = score(qd) - score(qd_uni)
            w = 1.0 / (1.0 + np.exp(-d / P['uni_blend']))
            qd = w * qd + (1.0 - w) * qd_uni
            self.info['uni_w'] = 1.0 - w
        if np.any(sat) and P['beta_creep'] > 0:
            qd = self._creep(qd, q, x, Jw, lo, hi, qe)
        # ---- light output low-pass (kills period-2 limit cycles of the SNS/escape logic)
        if P['lp_alpha'] < 1.0:
            qd = P['lp_alpha'] * qd + (1.0 - P['lp_alpha']) * self.qd_prev
            qd = np.minimum(np.maximum(qd, lo), hi)
        if P['stall_ticks'] > 0:
            sig_now = float(self.info.get('esc_sig', 0.0))
            if esc is not None and float((Jw @ qd) @ ch) < P['stall_frac'] * cn:
                if self.stall == 0:
                    self.stall_sig0 = sig_now
                self.stall += 1
                # stalled = no along-progress AND the escaped singular value is not growing
                if self.stall >= P['stall_ticks'] and sig_now < 1.2 * self.stall_sig0 + 0.005:
                    self.esc_bans.append(esc.copy())
                    self.esc_prev = None
                    self.stall = 0
            else:
                self.stall = 0
        # ---- uniform acceleration blend
        dq = qd - self.qd_prev
        m = float(np.max(np.abs(dq))) / (P['a_max'] * dt)
        if m > 1.0:
            qd = self.qd_prev + dq / m
            qd = np.minimum(np.maximum(qd, lo), hi)
        self.qd_prev = qd.copy()
        qn = q + qd * dt
        return np.minimum(np.maximum(qn, self.kin.lower), self.kin.upper)


def make_solver(kin, dt, **params):
    return NullEscape(kin, dt, **params)
