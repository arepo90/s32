"""qp_dik: constrained-QP differential-IK joystick servo for the dicerox 6R arm.

Every 10 ms tick solves one small strictly-convex QP over

    x = [qdot (6), s_lin, s_ang]

    min  || P W (J qdot - S v - k_fb e) ||^2                      task (S = diag(s_lin I3, s_ang I3))
       + rho_l |P W v_lin|^2 (1 - s_lin)^2 + rho_a |P W v_ang|^2 (1 - s_ang)^2    "slowing down" cost
       + qdot^T (D_sdls + mu I) qdot                                 selective damping (weak)
       + mu_sw g (n0 . qdot - r_sw)^2                                wrist reconfiguration bias (gated)
    s.t. lb <= qdot <= ub      velocity box ∩ position dampers ∩ elbow keep-out ∩ accel box
         0 <= s_lin, s_ang <= 1
         [optional] sigma_min velocity dampers (NEO style; off by default, see NOTES.md)

The slack scales s make the QP *direction-preserving*: when the joint box cannot
deliver the command it slows the command down instead of bending it. W is the
metric weight (angular rows x L), P a priority weight.

Solver: an in-file Goldfarb-Idnani dual active-set QP (exact, ~8 vars), with a
fast exit when the unconstrained optimum is already feasible.
"""

import math

import numpy as np
from scipy.linalg import lapack as _lapack


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rot_exp(w):
    th = math.sqrt(float(w @ w))
    if th < 1e-12:
        return np.eye(3)
    K = _skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rot_log(R):
    c = min(max((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0, -1.0), 1.0)
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    if math.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        ax = A[:, k] / math.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return th / (2.0 * math.sin(th)) * v


def _smooth(x):
    """C1 smoothstep on [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _spd_inv(H):
    # LAPACK potrf/potri: single-threaded path. (np.linalg.inv / solve(A, I) go through a
    # multi-RHS OpenBLAS path whose thread hand-off costs milliseconds on a loaded CPU.)
    c, info = _lapack.dpotrf(H, lower=1)
    if info == 0:
        r, info = _lapack.dpotri(c, lower=1)
        if info == 0:
            r = np.tril(r)
            return r + np.tril(r, -1).T
    return np.linalg.pinv(H)


def solve_qp(H, g, C, d, max_iter=80):
    """min 0.5 x'Hx + g'x  s.t.  C x >= d.  Goldfarb-Idnani dual active set.

    H must be SPD. Returns (x, active, ok). Rebuilds the small reduced system each
    iteration (no Givens updates): trivial at this size and easy to port/audit.
    """
    Hinv = _spd_inv(H)
    x = -Hinv @ g
    m = C.shape[0]
    if m == 0:
        return x, [], True
    A, u = [], np.zeros(0)
    it = 0
    while it < max_iter:
        it += 1
        s = C @ x - d
        p = int(np.argmin(s))
        if s[p] >= -1e-10 * (1.0 + abs(d[p])):
            return x, A, True
        if p in A:
            return x, A, False
        n_p = C[p]
        u_plus = np.append(u, 0.0)
        while True:
            it += 1
            Hnp = Hinv @ n_p
            if A:
                N = C[A].T
                HN = Hinv @ N
                M = N.T @ HN
                try:
                    r = np.linalg.solve(M, N.T @ Hnp)
                except np.linalg.LinAlgError:
                    r = np.linalg.lstsq(M, N.T @ Hnp, rcond=None)[0]
                z = Hnp - HN @ r
            else:
                r = np.zeros(0)
                z = Hnp
            t1, k = np.inf, -1
            for j in range(len(A)):
                if r[j] > 1e-14:
                    tj = u_plus[j] / r[j]
                    if tj < t1:
                        t1, k = tj, j
            zn = float(z @ n_p)
            t2 = -(float(n_p @ x) - d[p]) / zn if zn > 1e-14 else np.inf
            t = min(t1, t2)
            if not np.isfinite(t):
                return x, A, False
            if np.isfinite(t2):
                x = x + t * z
            u_plus = u_plus + t * np.append(-r, 1.0)
            if t == t2:
                A.append(p)
                u = u_plus
                break
            A.pop(k)
            u_plus = np.delete(u_plus, k)
            if it > max_iter:
                return x, A, False
    return x, A, False


# ----------------------------------------------------------------------------
# fast kinematics (all dicerox joint axes are +/- local z)
# ----------------------------------------------------------------------------
class _FastKin:
    def __init__(self, kin):
        self.Ro = [T[:3, :3].copy() for T in kin.origins]
        self.po = [T[:3, 3].copy() for T in kin.origins]
        self.sg = []
        self.generic = False
        for a in kin.axes:
            if abs(a[0]) > 1e-12 or abs(a[1]) > 1e-12:
                self.generic = True
            self.sg.append(1.0 if a[2] > 0 else -1.0)
        self.kin = kin

    def frames(self, q):
        """(R_ee, p_ee, z[6], p[6]) in base_link, same conventions as ArmKin.frames."""
        if self.generic:
            T, z, p = self.kin.frames(q)
            return T[:3, :3], T[:3, 3], z, p
        R = np.eye(3)
        pos = np.zeros(3)
        z = np.empty((6, 3))
        pj = np.empty((6, 3))
        for i in range(6):
            pos = pos + R @ self.po[i]
            R = R @ self.Ro[i]
            z[i] = self.sg[i] * R[:, 2]
            pj[i] = pos
            th = self.sg[i] * q[i]
            c, s = math.cos(th), math.sin(th)
            c0 = R[:, 0].copy()
            R[:, 0] = c * c0 + s * R[:, 1]
            R[:, 1] = c * R[:, 1] - s * c0
        return R, pos, z, pj

    @staticmethod
    def jac(pe, z, pj):
        J = np.empty((6, 6))
        J[:3] = np.cross(z, pe - pj).T
        J[3:] = z.T
        return J


# ----------------------------------------------------------------------------
class QPServo:
    def __init__(self, kin, dt,
                 L=0.25,              # m, angular-row weight (same as the benchmark metric)
                 w_lin=1.0,           # task priority weight, translation rows
                 w_ang=1.0,           # task priority weight, rotation rows
                 rho_l=10.0,          # cost of slowing translation (x |Wv|^2) vs. off-direction error
                 rho_a=10.0,          # cost of slowing rotation
                 sigma0=0.04,         # selective-damping onset (weighted sigma)
                 lam_max=0.01,        # peak per-mode damping
                 mu=1e-5,             # isotropic regularisation
                 vmax_frac=0.995,     # fraction of kin.vmax used as the hard velocity box
                 amax=20.0,           # rad/s^2 acceleration box (soft: yields to position bounds)
                 a_lim=8.0,           # rad/s^2 braking decel used by the joint-limit dampers
                 lim_margin=0.0,      # rad, extra margin inside the URDF limits
                 elbow_q3=2.9727,     # stretched-elbow angle (boundary singularity)
                 elbow_margin=0.10,   # rad, keep-out half-band around full stretch
                 a_elb=3.0,           # rad/s^2 braking decel toward the elbow band
                 k_fb=5.0,            # 1/s CLIK gain on the integrated reference
                 leash_p=0.01,        # m   max tracked position error (anti wind-up)
                 leash_r=0.04,        # rad max tracked orientation error
                 beta_ref=1.0,        # 0: reference = integrated scaled command; 1: = predicted motion
                 swing=True,          # wrist reconfiguration bias for the lost wrist direction
                 mu_sw=0.02,          # weight of the swing bias
                 k_sw=4.0,            # 1/s swing gain toward the alignment angle
                 v_sw=1.45,           # rad/s swing speed cap
                 need0=1.0,           # gate opens when the direct J4/J6 rate would be need0 x vcap
                 need_w=1.0,          # ... and is fully open at (need0 + need_w) x vcap
                 sw_vcap=1.0,         # rad/s reference J4/J6 rate for the "need" ratio
                 sw_margin=0.04,      # rad, keep swing targets off the J4/J6 limits
                 sw_demand=0.03,      # rad/s in-plane wrist demand for a fully open gate
                 q5_on=0.12,          # rad, swing allowed only while |q5| < q5_on + q5_w
                 q5_w=0.15,
                 adapt=True,          # shrink the slow-down reward when the QP would add unwanted motion
                 u0=0.2,              # unwanted/along ratio where shrinking starts
                 u1=0.7,              # ... and is complete
                 rho_lo=0.05,         # rho multiplier at u1
                 u_pow=0.0,           # beyond u1 the multiplier keeps falling as (u1/u)^u_pow
                 neo=False,           # sigma_min velocity damper (NEO-style), experiment only
                 neo_si=0.03, neo_ss=0.005, neo_xi=0.5,
                 # ---- [WRIST TRACK] grafts #3/#4/#5 (see _wrist_swing). All flags default ON;
                 # with all three off, the original _swing_pref runs unchanged.
                 sw_prop=True,        # #3 swing rate proportional to lost demand, stick-ramped
                 sw_branch=True,      # #4 non-local limit-aware J4 branch (+ hysteresis/dwell)
                 sw_couple=True,      # #5 exact arm/wrist coupling for the wrist demand
                 sw_wref=0.5,         # rad/s: exact J4 rate |w_n|/|sin q5| at which the swing is full rate
                 sw_vfull=0.15,       # m/s   full-stick linear speed (stick-magnitude normalisation)
                 sw_wfull=0.5,        # rad/s full-stick angular speed
                 sw_mref=0.5,         # stick fraction at which the swing ramp reaches 1
                 sw_pow=3.0,          # ramp = min(1, m/sw_mref)^sw_pow
                 sw_mdecay=2.0,       # 1/s: stick magnitude for the ramp is peak-held, decaying at this rate
                 sw_lead=0.05,        # s: stick-rate lead, m_eff = m + sw_lead * max(dm/dt, 0) (a stick being
                                      #    pushed up is treated as where it is heading; not peak-held)
                 sw_gmix=True,        # n0 pin weight = g5 * max(1 - ramp, base gate) instead of g5
                 sw_hyst_err=0.10,    # rad: other branch must cut the residual by this much to switch
                 sw_hyst_rot=0.35,    # rad: ... or (equal residual) be this much shorter
                 sw_dwell=0.3,        # s: minimum time on a branch before switching
                 sw_s_tie=0.05,       # |sin q5| above which, between equal-residual branches, the one whose
                                      # first-order effect agrees with the demand is preferred (donor s_tie)
                 sw_floor_arm=1e-4,   # arm 3x3 singular values below this are dropped (pinv), not damped
                 sw_acc_on=0.10,      # rad: accumulated lost rotation where the sustained-demand ramp starts
                 sw_acc_full=0.20,    # rad: ... and is complete
                 sw_acc_tau=5.0,      # s: leak time constant of the accumulated lost rotation
                 ):
        self.kin, self.dt = kin, dt
        self.fk = _FastKin(kin)
        self.Wm = np.array([1, 1, 1, L, L, L], float)
        self.Wp = self.Wm * np.array([w_lin] * 3 + [w_ang] * 3, float)
        self.rho_l, self.rho_a = rho_l, rho_a
        self.sigma0, self.lam_max, self.mu = sigma0, lam_max, mu
        self.vmax = kin.vmax * vmax_frac
        self.amax, self.a_lim = amax, a_lim
        self.lo = kin.lower + lim_margin
        self.hi = kin.upper - lim_margin
        self.elbow_q3, self.elbow_margin, self.a_elb = elbow_q3, elbow_margin, a_elb
        self.k_fb, self.leash_p, self.leash_r = k_fb, leash_p, leash_r
        self.beta_ref = beta_ref
        self.swing, self.mu_sw, self.k_sw, self.v_sw = swing, mu_sw, k_sw, v_sw
        self.need0, self.need_w, self.sw_vcap = need0, need_w, sw_vcap
        self.sw_margin, self.sw_demand = sw_margin, sw_demand
        self.q5_on, self.q5_w = q5_on, q5_w
        self.adapt, self.u0, self.u1, self.rho_lo, self.u_pow = adapt, u0, u1, rho_lo, u_pow
        self.neo, self.neo_si, self.neo_ss, self.neo_xi = neo, neo_si, neo_ss, neo_xi
        # [WRIST TRACK] params
        self.sw_prop, self.sw_branch, self.sw_couple = sw_prop, sw_branch, sw_couple
        self.sw_wref, self.sw_vfull, self.sw_wfull = sw_wref, sw_vfull, sw_wfull
        self.sw_mref, self.sw_pow, self.sw_mdecay = sw_mref, sw_pow, sw_mdecay
        self.sw_hyst_err, self.sw_hyst_rot = sw_hyst_err, sw_hyst_rot
        self.sw_dwell_n = int(round(sw_dwell / dt))
        self.sw_s_tie = sw_s_tie
        self.sw_lead, self.sw_gmix = sw_lead, sw_gmix
        self.sw_floor_arm = sw_floor_arm
        self.sw_acc_on, self.sw_acc_full, self.sw_acc_tau = sw_acc_on, sw_acc_full, sw_acc_tau
        self.n0 = np.array([0, 0, 0, 1, 0, -1], float) / math.sqrt(2.0)
        self.C = np.vstack([np.eye(8), -np.eye(8)])
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------
    def reset(self, q0):
        q0 = np.asarray(q0, float)
        R, pe, _, _ = self.fk.frames(q0)
        self.p_ref, self.R_ref = pe.copy(), R.copy()
        self.qd_prev = np.zeros(6)
        self.sw_dir = 0.0
        self.sw_d, self.sw_held = 0, 0      # [WRIST TRACK] chosen J4 branch (+1/-1/0), ticks held
        self.sw_acc = 0.0                   # [WRIST TRACK] leaky integral of the lost rotation (rad)
        self.sw_m = 0.0                     # [WRIST TRACK] peak-held stick magnitude
        self.sw_mraw = 0.0                  # [WRIST TRACK] previous raw stick magnitude (for the lead)
        self.elbow_side = 1.0 if q0[2] > self.elbow_q3 else -1.0
        self.info = {}

    # ------------------------------------------------------------------
    def _vlim(self, d, a):
        """Max speed toward a wall d rad away so that braking at a stops at the wall (discrete)."""
        if d <= 0.0:
            return 0.0
        h = a * self.dt
        return h * (math.sqrt(0.25 + 2.0 * d / (h * self.dt)) - 0.5)

    def _bounds(self, q):
        vm, dt = self.vmax, self.dt
        lb, ub = -vm.copy(), vm.copy()
        for i in range(6):
            ub[i] = min(ub[i], self._vlim(self.hi[i] - q[i], self.a_lim))
            lb[i] = max(lb[i], -self._vlim(q[i] - self.lo[i], self.a_lim))
        # elbow stretch keep-out band (boundary singularity treated like a joint limit)
        if self.elbow_side < 0:
            ub[2] = min(ub[2], self._vlim((self.elbow_q3 - self.elbow_margin) - q[2], self.a_elb))
        else:
            lb[2] = max(lb[2], -self._vlim(q[2] - (self.elbow_q3 + self.elbow_margin), self.a_elb))
        # acceleration box (lowest priority)
        alo, ahi = self.qd_prev - self.amax * dt, self.qd_prev + self.amax * dt
        lb2, ub2 = np.maximum(lb, alo), np.minimum(ub, ahi)
        for i in np.where(lb2 > ub2)[0]:
            v = min(max(self.qd_prev[i], lb[i]), ub[i])
            lb2[i] = ub2[i] = v
        # hard guard: never step past a URDF limit
        lb2 = np.maximum(lb2, (self.kin.lower - q) / dt)
        ub2 = np.minimum(ub2, (self.kin.upper - q) / dt)
        lb2 = np.minimum(lb2, ub2)
        return lb2, ub2

    # ------------------------------------------------------------------
    def _swing_pref(self, q, z, pj, pe, J, xd):
        """Gated preferred J4/J6 counter-rotation rate r (qd4 = r, qd6 = -r) that turns
        the J5 axis toward the wrist angular velocity the (near-)straight wrist cannot make."""
        # Decoupled demand: the arm (J1..J3) must move the wrist centre, the wrist supplies
        # whatever angular velocity the arm does not. (Solving both jointly would let a
        # singular ARM push its translation onto wrist rotation and trigger false swings.)
        wc = pj[4]
        v_wc = xd[:3] - np.cross(xd[3:], pe - wc)
        Ja = np.cross(z[:3], wc - pj[:3]).T          # 3x3 arm Jacobian at the wrist centre
        qa = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(3), v_wc)
        ww = xd[3:] - J[3:, :3] @ qa                  # angular velocity the wrist must supply
        a4, a5 = z[3], z[4]
        nn = np.cross(a4, a5)
        nn /= max(np.linalg.norm(nn), 1e-9)
        al, be = float(ww @ a5), float(ww @ nn)
        mag = math.hypot(al, be)
        s5 = abs(math.sin(q[4]))
        need = abs(be) / (max(s5, 1e-4) * self.sw_vcap)
        g5 = 1.0 - _smooth((abs(q[4]) - self.q5_on) / self.q5_w)
        gate = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand) * g5
        if gate <= 0.0:
            self.sw_dir = 0.0
            return 0.0, 0.0, need
        # first-order effect of the counter-rotation on the weighted demand
        f1 = float((self.Wm * (J[:, 3] - J[:, 5])) @ (self.Wm * xd))
        d1 = math.atan2(be, al)
        d2 = d1 - math.pi if d1 > 0 else d1 + math.pi
        m = self.sw_margin
        dmin = max(self.lo[3] + m - q[3], q[5] - (self.hi[5] - m))
        dmax = min(self.hi[3] - m - q[3], q[5] - (self.lo[5] + m))
        best, bscore = 0.0, -np.inf
        for dd, j5dir in ((d1, 1.0), (d2, -1.0)):
            dc = min(max(dd, dmin), dmax) if dmin <= dmax else 0.0
            score = math.cos(dd - dc) - 0.05 * abs(dc)
            room5 = (self.hi[4] - q[4]) if j5dir > 0 else (q[4] - self.lo[4])
            score -= 0.3 * max(0.0, 0.5 - room5)
            if self.sw_dir != 0.0 and dc * self.sw_dir > 0:
                score += 0.15                      # hysteresis: keep the chosen side
            elif dc * f1 > 0:
                score += 0.05                      # agree with first-order effect
            if score > bscore:
                best, bscore = dc, score
        r = max(-self.v_sw, min(self.v_sw, self.k_sw * best))
        self.sw_dir = math.copysign(1.0, best) if abs(best) > 1e-3 else 0.0
        return r, gate, need

    # ------------------------------------------------------------------
    # [WRIST TRACK] grafts #3 (rate ~ lost demand), #4 (non-local J4 branch), #5 (exact coupling)
    # ------------------------------------------------------------------
    def _wrist_demand(self, z, pj, pe, xd):
        """Wrist angular-velocity demand split on (a5, n = a4 x a5).

        #5 exact coupling: the arm (J1..J3) moves the wrist centre for the angular velocity the
        wrist can actually ACHIEVE (w - beta n), so the lost component never drags the arm along:
            qa = Ja^+ (v - (w - beta n) x r),  beta = (w - Jwa qa) . n   (scalar fixed point, closed form)
        Ja^+ is an SVD pseudo-inverse with modes below sw_floor_arm dropped (no Tikhonov damping)."""
        wc = pj[4]
        r = pe - wc
        v, w = xd[:3], xd[3:]
        Ja = np.cross(z[:3], wc - pj[:3]).T
        Jwa = z[:3].T
        a4, a5 = z[3], z[4]
        n = np.cross(a4, a5)
        n /= max(np.linalg.norm(n), 1e-9)
        if not self.sw_couple:                      # original damped 3x3
            qa = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(3), v - np.cross(w, r))
            ww = w - Jwa @ qa
            return float(ww @ a5), float(ww @ n), n
        U, S, Vt = np.linalg.svd(Ja)
        inv = np.where(S > self.sw_floor_arm, 1.0 / np.maximum(S, 1e-300), 0.0)
        P = (Vt.T * inv) @ U.T
        qa0 = P @ (v - np.cross(w, r))
        gq = P @ np.cross(n, r)
        b0 = float((w - Jwa @ qa0) @ n)
        den = 1.0 + float(n @ (Jwa @ gq))
        beta = b0 / den if abs(den) > 0.2 else b0
        ww = w - Jwa @ (qa0 + beta * gq)
        return float(ww @ a5), beta, n

    def _branch_plan(self, q, al, be, c, fo):
        """#4: J4 rotation that aligns a5 with the demanded tilt line (mod pi) -- the exact
        spherical-wrist subproblem (a5 turns about a4 under J4; J6 = -dJ4/cos q5 keeps the tool) --
        for d = +1 / -1, and the fraction t of it that fits BOTH the J4 and J6 limits.
        Pick: smallest residual, then (only if |sin q5| >= sw_s_tie) the branch whose first-order
        effect fo = sign of the J4/J6 counter-rotation that helps the demand agrees, then smaller
        rotation, then +1. Hysteresis + minimum dwell before leaving the current branch."""
        dp = math.atan2(be, al) % math.pi
        m = self.sw_margin
        lo4, hi4, lo6, hi6 = self.lo[3] + m, self.hi[3] - m, self.lo[5] + m, self.hi[5] - m
        cc = c if abs(c) > 0.3 else math.copysign(0.3, c)
        cands = []
        for d, delta in ((1, dp), (-1, dp - math.pi)):
            t = 1.0
            if abs(delta) > 1e-9:
                q4t = q[3] + delta
                if q4t > hi4:
                    t = min(t, max(hi4 - q[3], 0.0) / delta)
                if q4t < lo4:
                    t = min(t, max(q[3] - lo4, 0.0) / -delta)
                d6 = -delta / cc
                q6t = q[5] + d6
                if q6t > hi6:
                    t = min(t, max(hi6 - q[5], 0.0) / d6)
                if q6t < lo6:
                    t = min(t, max(q[5] - lo6, 0.0) / -d6)
            t = max(t, 0.0)
            cands.append((d, delta, t, abs(delta) * (1.0 - t)))
        best = min(cands, key=lambda k: (round(k[3], 3), 0 if fo == 0 or k[0] == fo else 1,
                                         round(abs(k[1]), 3), -k[0]))
        if self.sw_d != 0 and best[0] != self.sw_d:
            cur = cands[0] if cands[0][0] == self.sw_d else cands[1]
            better = (cur[3] - best[3] > self.sw_hyst_err) or \
                (abs(cur[3] - best[3]) <= self.sw_hyst_err and abs(cur[1]) - abs(best[1]) > self.sw_hyst_rot)
            if not (better and self.sw_held >= self.sw_dwell_n):
                best = cur
        if best[0] != self.sw_d:
            self.sw_d, self.sw_held = best[0], 0
        else:
            self.sw_held += 1
        return best[1], best[2]

    def _branch_base(self, q, al, be, f1):
        """Original local branch scoring (used when sw_branch=False). Returns (delta, t=1)."""
        d1 = math.atan2(be, al)
        d2 = d1 - math.pi if d1 > 0 else d1 + math.pi
        m = self.sw_margin
        dmin = max(self.lo[3] + m - q[3], q[5] - (self.hi[5] - m))
        dmax = min(self.hi[3] - m - q[3], q[5] - (self.lo[5] + m))
        best, bscore = 0.0, -np.inf
        for dd, j5dir in ((d1, 1.0), (d2, -1.0)):
            dc = min(max(dd, dmin), dmax) if dmin <= dmax else 0.0
            score = math.cos(dd - dc) - 0.05 * abs(dc)
            room5 = (self.hi[4] - q[4]) if j5dir > 0 else (q[4] - self.lo[4])
            score -= 0.3 * max(0.0, 0.5 - room5)
            if self.sw_dir != 0.0 and dc * self.sw_dir > 0:
                score += 0.15
            elif dc * f1 > 0:
                score += 0.05
            if score > bscore:
                best, bscore = dc, score
        self.sw_dir = math.copysign(1.0, best) if abs(best) > 1e-3 else 0.0
        return best, 1.0

    def _wrist_swing(self, q, z, pj, pe, J, xd, v):
        """Replacement for _swing_pref: returns (r, weight gate, need) for the n0 soft cost.

        #3: r = d * min(v_sw, k_sw |delta_rem|) * clip(|w_n| / (|sin q5| w_ref), 0, 1) * ramp(stick),
            ramp = min(1, m / sw_mref)^sw_pow, m = stick magnitude. No floor: the rate goes to 0 with
            the lost demand and with the stick. The cost weight is mu_sw * g5 (q5 proximity only), so
            within the near-singular band the J4/J6 null rate is set by r and the QP cannot whip the
            wrist through the weak first-order counter-rotation (8/|sin q5| rad per m-eq) either."""
        # stick magnitude for the ramp: peak-held (a reversal keeps the swing going) plus a rate lead
        # (a stick being pushed up counts as where it is heading; the lead is not peak-held)
        mr = max(math.sqrt(float(v[:3] @ v[:3])) / self.sw_vfull, math.sqrt(float(v[3:] @ v[3:])) / self.sw_wfull)
        self.sw_m = max(mr, self.sw_m - self.sw_mdecay * self.dt)
        self._stick_m = max(self.sw_m, mr + self.sw_lead * max(mr - self.sw_mraw, 0.0) / self.dt)
        self.sw_mraw = mr
        g5 = 1.0 - _smooth((abs(q[4]) - self.q5_on) / self.q5_w)
        al, be, n = self._wrist_demand(z, pj, pe, xd)
        s5 = abs(math.sin(q[4]))
        if g5 <= 0.0:
            self.sw_acc *= 1.0 - self.dt / self.sw_acc_tau
            return 0.0, 0.0, 0.0
        if self.sw_prop:    # leaky integral of the rotation the straight wrist cannot make
            lost = abs(be) * min(1.0, abs(be) / (max(s5, 1e-4) * self.sw_wref)) * g5
            self.sw_acc += self.dt * (lost - self.sw_acc / self.sw_acc_tau)
        mag = math.hypot(al, be)
        if self.sw_prop:
            need = abs(be) / (max(s5, 1e-4) * self.sw_wref)
            ramp = min(1.0, self._stick_m / self.sw_mref) ** self.sw_pow
            # sustained demand: once the operator has asked for > sw_acc_on rad of rotation the wrist
            # cannot make, reconfigure regardless of how small the stick is
            ramp = max(ramp, _smooth((self.sw_acc - self.sw_acc_on) / (self.sw_acc_full - self.sw_acc_on)))
            gate = g5
            if self.sw_gmix:
                # the n0 rate is pinned to r only as far as the stick is small (1 - ramp): a big stick gets
                # the base gate, so the QP may still use J4/J6 counter-rotation as a first-order
                # substitute (e.g. for a pinned J1) where the decoupled demand sees no lost rotation
                gb = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand)
                gate = g5 * max(1.0 - ramp, gb)
                if gate <= 0.0:
                    return 0.0, 0.0, need
        else:
            need = abs(be) / (max(s5, 1e-4) * self.sw_vcap)
            gate = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand) * g5
            if gate <= 0.0:
                self.sw_dir = 0.0
                return 0.0, 0.0, need
        if mag < 1e-9:
            return 0.0, gate, need
        f1 = float((self.Wm * (J[:, 3] - J[:, 5])) @ (self.Wm * xd))
        if self.sw_branch:
            fo = (1 if f1 > 0 else -1) if (s5 >= self.sw_s_tie and abs(f1) > 1e-12) else 0
            delta, t = self._branch_plan(q, al, be, float(z[5] @ z[3]), fo)
        else:
            delta, t = self._branch_base(q, al, be, f1)
        rem = abs(delta) * t
        if self.sw_prop:
            rate = min(self.v_sw, self.k_sw * rem) * min(1.0, need) * ramp
        else:
            rate = min(self.v_sw, self.k_sw * rem)
        return math.copysign(rate, delta), gate, need

    # ------------------------------------------------------------------
    def _neo_rows(self, q, S, U, Vt):
        """Linearised sigma_min damper: dsigma/dq . qd >= -xi (sigma - ss)/(si - ss)."""
        rows, rhs = [], []
        smin = S[-1]
        if smin >= self.neo_si:
            return rows, rhs
        eps = 1e-6
        grad = np.empty(6)
        for i in range(6):
            qq = q.copy()
            qq[i] += eps
            R, pe, z, pj = self.fk.frames(qq)
            Jw = self.fk.jac(pe, z, pj) * self.Wm[:, None]
            grad[i] = (np.linalg.svd(Jw, compute_uv=False)[-1] - smin) / eps
        row = np.zeros(8)
        row[:6] = grad
        rows.append(row)
        rhs.append(-self.neo_xi * (smin - self.neo_ss) / (self.neo_si - self.neo_ss))
        return rows, rhs

    # ------------------------------------------------------------------
    @staticmethod
    def _unwanted_ratio(a, wl, wa):
        """|motion in directions the stick did not ask for| / |progress along what it asked|.
        Dropping a commanded group (e.g. roll blocked, lift continues) is NOT unwanted motion."""
        along, unw2 = 0.0, 0.0
        for sl, w in ((slice(0, 3), wl), (slice(3, 6), wa)):
            ag = a[sl]
            nw = math.sqrt(float(w @ w))
            if nw > 1e-9:
                c = float(ag @ w) / nw
                along += max(c, 0.0)
                unw2 += float(ag @ ag) - c * c + min(c, 0.0) ** 2
            else:
                unw2 += float(ag @ ag)
        return math.sqrt(max(unw2, 0.0)) / max(along, 1e-6)

    # ------------------------------------------------------------------
    def step(self, q, twist):
        q = np.asarray(q, float).reshape(6)
        v = np.asarray(twist, float).reshape(6)
        dt = self.dt
        R, pe, z, pj = self.fk.frames(q)
        J = self.fk.jac(pe, z, pj)
        released = not bool(np.any(np.abs(v) > 1e-9))
        if released:
            self.p_ref, self.R_ref = pe.copy(), R.copy()
            fb = np.zeros(6)
        else:
            ep = self.p_ref - pe
            er = _rot_log(self.R_ref @ R.T)
            npn, nrn = np.linalg.norm(ep), np.linalg.norm(er)
            if npn > self.leash_p:
                ep *= self.leash_p / npn
                self.p_ref = pe + ep
            if nrn > self.leash_r:
                er *= self.leash_r / nrn
                self.R_ref = _rot_exp(er) @ R
            fb = self.k_fb * np.concatenate([ep, er])

        Wp = self.Wp
        JW = J * Wp[:, None]
        U, S, Vt = np.linalg.svd(JW)
        lam2 = np.where(S < self.sigma0, self.lam_max ** 2 * (1.0 - (S / self.sigma0) ** 2), 0.0)
        Dm = (Vt.T * lam2) @ Vt + self.mu * np.eye(6)

        r_sw, gate, need = 0.0, 0.0, 0.0
        if self.swing and not released:
            if self.sw_prop or self.sw_branch or self.sw_couple:      # [WRIST TRACK] hook
                r_sw, gate, need = self._wrist_swing(q, z, pj, pe, J, v + fb, v)
            else:
                r_sw, gate, need = self._swing_pref(q, z, pj, pe, J, v + fb)

        # ---- QP in x = [qd(6), s_l, s_a]
        A = np.zeros((6, 8))
        A[:, :6] = JW
        wl = Wp[:3] * v[:3]
        wa = Wp[3:] * v[3:]
        A[:3, 6] = -wl
        A[3:, 7] = -wa
        b = Wp * fb
        H = A.T @ A
        g = -A.T @ b
        H[:6, :6] += Dm
        if gate > 0.0:
            ws = self.mu_sw * gate
            H[:6, :6] += ws * np.outer(self.n0, self.n0)
            g[:6] -= ws * self.n0 * (math.sqrt(2.0) * r_sw)
        lb, ub = self._bounds(q)
        lo = np.concatenate([lb, [0.0, 0.0]])
        hi = np.concatenate([ub, [1.0, 1.0]])
        C, d = self.C, np.concatenate([lo, -hi])
        if self.neo and not released:
            rows, rhs = self._neo_rows(q, S, U, Vt)
            if rows:
                C = np.vstack([C] + rows)
                d = np.concatenate([d, rhs])
        nl, na = float(wl @ wl), float(wa @ wa)

        def solve(scale):
            Hs, gs = H.copy(), g.copy()
            cl = scale * self.rho_l * nl + 1e-9
            ca = scale * self.rho_a * na + 1e-9
            Hs[6, 6] += cl
            gs[6] -= cl
            Hs[7, 7] += ca
            gs[7] -= ca
            x, act, ok = solve_qp(Hs, gs, C, d)
            if not ok or not np.all(np.isfinite(x)):
                x = np.clip(x if np.all(np.isfinite(x)) else np.zeros(8), lo, hi)
            return np.clip(x, lo, hi), act

        x, act = solve(1.0)
        u = 0.0
        if self.adapt and not released:
            u = self._unwanted_ratio(Wp * (J @ x[:6] - fb), wl, wa)
            if u > self.u0:
                f = self.rho_lo + (1.0 - self.rho_lo) * (1.0 - _smooth((u - self.u0) / (self.u1 - self.u0)))
                if u > self.u1:          # keep shrinking: mostly-sideways motion should all but stop
                    f *= (self.u1 / u) ** self.u_pow
                x, act = solve(f)
        qd = x[:6]
        s_l, s_a = float(x[6]), float(x[7])
        qn = np.clip(q + qd * dt, self.kin.lower, self.kin.upper)
        self.qd_prev = (qn - q) / dt
        if not released:
            # reference advances by the scaled command plus beta x the deliberate residual the
            # QP chose to accept (J qd - S v); beta = 1 means CLIK only fights integration error.
            sv = np.concatenate([s_l * v[:3], s_a * v[3:]])
            adv = sv + self.beta_ref * (J @ qd - sv - fb)
            self.p_ref = self.p_ref + adv[:3] * dt
            self.R_ref = _rot_exp(adv[3:] * dt) @ self.R_ref
        self.info = dict(u=u, s_l=s_l, s_a=s_a, smin=float(S[-1]), gate=gate, need=need, r_sw=r_sw, act=act)
        return qn


def make_solver(kin, dt, **params):
    return QPServo(kin, dt, **params)
