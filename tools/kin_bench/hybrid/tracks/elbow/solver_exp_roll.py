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
                 # ---- [ELBOW TRACK, graft #6] elbow branch safety + shoulder escape probe
                 elbow_urdf=True,     # q3* from the URDF (golden-section on reach) instead of elbow_q3
                 elbow_probe=True,    # q0/resync within elbow_tie of q3*: pick the branch by a two-sided probe
                 elbow_tie=0.02,      # rad
                 elbow_recentre=True, # q inside the keep-out band (q0 / resync): leave it at bounded speed
                 v_rc=0.3,            # rad/s re-centre speed cap (only while the stick is active)
                 k_rc=3.0,            # 1/s re-centre gain on the band penetration
                 a_rc=5.0,            # rad/s^2 re-centre speed ramp (no velocity step)
                 sh_escape=True,      # shoulder escape: move the wrist centre off the J1 axis
                 sh_rot=0.0,          # share of the rotation-induced wrist-centre demand (w x r) counted
                 mu_sh=2.0,           # weight of the radial wrist-centre bias (task rows weigh 1)
                 sh_w1=1.0,           # rad/s J1 rate the escape radius is sized for
                 sh_need0=1.0,        # gate opens when |v_lat| / (rho w1) exceeds need0 ...
                 sh_need_w=1.0,       # ... fully open at need0 + need_w
                 sh_demand=0.03,      # m/s lateral wrist-centre demand for a fully open gate
                 sh_kr=4.0,           # 1/s radial gain toward the target radius
                 sh_vr=1.0,           # radial speed cap as a multiple of |v_lat|
                 sh_j1room=0.1,       # rad: escape fades out when J1 has less room than this
                 sh_rfrac=0.5,        # escape off when the command drives the wc toward the axis at >= this x |v_lat|
                 sh_lock=0.01,        # m: beyond this radius the side is the current side (no probe)
                 sh_lev=1.3,          # side choice: J1-lever ratio that decides before progress/headroom
                 sh_hold=False, sh_crit='g4', sh_feps=0.02, sh_ftol=0.03, sh_j1hold=True,
                 sh_roll=True, sh_roll_dt=0.05, sh_roll_n=12, sh_roll_lam=0.02, sh_roll_tol=0.05,
                 pr_step=0.10,        # rad probe step (two-sided probe)
                 pr_ret=0.004,        # weighted m: tolerated second-order retreat of a probe
                 pr_sig_e=0.06,       # weighted sigma below which a mode counts as near-singular
                 pr_sig_tol=0.02,     # probe side rejected if any near-singular sigma slope < -tol
                 pr_eps=0.01,         # rad, step for that slope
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
        self.n0 = np.array([0, 0, 0, 1, 0, -1], float) / math.sqrt(2.0)
        self.C = np.vstack([np.eye(8), -np.eye(8)])
        # [ELBOW TRACK] elbow / shoulder parameters
        self.elbow_probe, self.elbow_tie = elbow_probe, elbow_tie
        self.elbow_recentre, self.v_rc, self.k_rc, self.a_rc = elbow_recentre, v_rc, k_rc, a_rc
        self.sh_escape, self.mu_sh, self.sh_w1, self.sh_rot = sh_escape, mu_sh, sh_w1, sh_rot
        self.sh_need0, self.sh_need_w, self.sh_demand = sh_need0, sh_need_w, sh_demand
        self.sh_kr, self.sh_vr, self.sh_lock, self.sh_j1room = sh_kr, sh_vr, sh_lock, sh_j1room
        self.sh_rfrac, self.sh_lev = sh_rfrac, sh_lev
        self.sh_hold, self.sh_crit, self.sh_feps, self.sh_ftol = sh_hold, sh_crit, sh_feps, sh_ftol
        self.sh_j1hold = sh_j1hold
        self.sh_roll, self.sh_roll_dt, self.sh_roll_n = sh_roll, sh_roll_dt, sh_roll_n
        self.sh_roll_lam, self.sh_roll_tol = sh_roll_lam, sh_roll_tol
        self.pr_step, self.pr_ret, self.pr_sig_e = pr_step, pr_ret, pr_sig_e
        self.pr_sig_tol, self.pr_eps = pr_sig_tol, pr_eps
        if elbow_urdf:
            self.elbow_q3 = self._stretch_angle()
        self._cmd_active = False
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------
    def reset(self, q0):
        q0 = np.asarray(q0, float)
        R, pe, _, _ = self.fk.frames(q0)
        self.p_ref, self.R_ref = pe.copy(), R.copy()
        self.qd_prev = np.zeros(6)
        self.sw_dir = 0.0
        self.elbow_side = 1.0 if q0[2] > self.elbow_q3 else -1.0
        self.sh_side = 0.0           # [ELBOW TRACK] latched radial escape side (+/-1, 0 = none)
        self._elbow_pending = bool(self.elbow_probe and abs(q0[2] - self.elbow_q3) < self.elbow_tie)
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
        if self.elbow_recentre:                      # [ELBOW TRACK] hook: leave the band if inside
            self._recentre(q, lb, ub)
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
    # [ELBOW TRACK, graft #6] elbow branch safety + shoulder escape
    # ------------------------------------------------------------------
    def _stretch_angle(self):
        """q3* = the J3 angle that maximises |wrist centre - J2 origin| (full stretch), from the
        URDF by golden-section search (independent of q2, checked at a few q2)."""
        def reach(x):
            _, _, _, pj = self.fk.frames(np.array([0.0, -1.0, x, 0.0, 0.0, 0.0]))
            return float(np.linalg.norm(pj[4] - pj[1]))
        a, b = max(self.kin.lower[2], 1.5), self.kin.upper[2]
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(80):
            c, d = b - gr * (b - a), a + gr * (b - a)
            if reach(c) > reach(d):
                b = d
            else:
                a = c
        return 0.5 * (a + b)

    def _recentre_target(self, q):
        """q3 inside the keep-out band (start / resync there): J3 rate that leaves the band
        toward its near edge (away from q3*), ramped from the previous rate; None when outside
        the band or the stick is released (a released stick never moves the arm)."""
        if not self._cmd_active:
            return None
        m = self.elbow_margin
        ramp = self.a_rc * self.dt
        if self.elbow_side < 0:
            pen = q[2] - (self.elbow_q3 - m)
            if pen > 0.0:
                return max(-min(self.v_rc, self.k_rc * pen), self.qd_prev[2] - ramp)
        else:
            pen = (self.elbow_q3 + m) - q[2]
            if pen > 0.0:
                return min(min(self.v_rc, self.k_rc * pen), self.qd_prev[2] + ramp)
        return None

    def _recentre(self, q, lb, ub):
        """The bound toward q3* becomes the (negative) re-centre rate. A one-sided bound, not a
        cost: leaving the band faster (e.g. an inward command) stays free. (A soft quadratic
        pull was tried: it brakes fast inward motion; stretch_wrist_combo 0.87 -> 0.52-0.76.)"""
        t = self._recentre_target(q)
        if t is None:
            return
        if self.elbow_side < 0:
            ub[2] = min(ub[2], t)
            lb[2] = min(lb[2], ub[2])
        else:
            lb[2] = max(lb[2], t)
            ub[2] = max(ub[2], lb[2])

    def _shoulder_geom(self, z, pj):
        """(rho_s, rho, e_r, e_l, Jwc): signed wrist-centre offset from the J1 axis along the
        arm-plane radial direction e_r = a2 x a1 (continuous through the axis), its magnitude,
        the lateral unit vector e_l = a1 x e_r, and the 3x3 wrist-centre position Jacobian."""
        a1, wc = z[0], pj[4]
        dv = wc - pj[0]
        rv = dv - float(dv @ a1) * a1
        er = np.cross(z[1], a1)
        er /= max(np.linalg.norm(er), 1e-9)
        el = np.cross(a1, er)
        Jwc = np.cross(z[:3], wc - pj[:3]).T
        return float(rv @ er), float(np.linalg.norm(rv)), er, el, Jwc

    def _probe_side(self, q, d_pair, ch, S, band=True):
        """Two-sided probe (null_escape style, extended): for each candidate joint direction
        returns a score or None if rejected. Rejection: second-order retreat against the command
        beyond pr_ret, or ANY near-singular weighted sigma decreasing faster than pr_sig_tol.
        Ranking: progress along the command, then joint headroom."""
        R0, p0, _, _ = self.fk.frames(q)
        near = np.where(S < self.pr_sig_e)[0]
        out = []
        for d in d_pair:
            if d is None:
                out.append(None)
                continue
            head = 4.0
            for i in range(6):
                if d[i] > 0.05:
                    head = min(head, (self.hi[i] - q[i]) / d[i])
                elif d[i] < -0.05:
                    head = min(head, (self.lo[i] - q[i]) / d[i])
            if not band:
                pass
            elif d[2] > 0.05 and self.elbow_side < 0:
                head = min(head, (self.elbow_q3 - self.elbow_margin - q[2]) / d[2])
            elif d[2] < -0.05 and self.elbow_side > 0:
                head = min(head, (self.elbow_q3 + self.elbow_margin - q[2]) / d[2])
            if head < 0.02:
                out.append(None)
                continue
            qp = q + self.pr_step * d
            Rp, pp, _, _ = self.fk.frames(qp)
            dx = self.Wm * np.concatenate([pp - p0, _rot_log(Rp @ R0.T)])
            prog = float(dx @ ch) / self.pr_step
            if prog < -self.pr_ret:
                out.append(None)
                continue
            if len(near):
                Re, pe2, ze, pje = self.fk.frames(q + self.pr_eps * d)
                Se = np.linalg.svd(self.fk.jac(pe2, ze, pje) * self.Wm[:, None], compute_uv=False)
                if np.min((Se[near] - S[near]) / self.pr_eps) < -self.pr_sig_tol:
                    out.append(None)
                    continue
            out.append((prog, min(head, 2.5)))
        return out

    def _elbow_latch(self, q, v, Vt, S):
        """Exact-stretch start: choose the elbow branch on the first commanded tick with the
        two-sided probe along +/- the near-singular right-singular vector with the largest J3
        share (the stretch mode: J2/J3 combination with zero first-order tool motion).
        Ranking: rejection (retreat against the command / any near-singular sigma falling), then
        headroom (the branch is a long-lived choice: the far side has only ~0.5 rad before the J3
        limit), then progress along the command, then the near (q3 < q3*) branch."""
        self._elbow_pending = False
        near = np.where(S < self.pr_sig_e)[0]
        if not len(near):
            return
        k = int(near[np.argmax(np.abs(Vt[near, 2]))])
        dk = Vt[k] * math.copysign(1.0, Vt[k, 2])
        if abs(dk[2]) < 0.2:
            return
        c = self.Wm * v
        ch = c / max(np.linalg.norm(c), 1e-9)
        up, dn = self._probe_side(q, (dk, -dk), ch, S, band=False)
        if up is None and dn is None:
            return
        if up is None or dn is None:
            side = -1.0 if up is None else 1.0
        elif max(up[1], dn[1]) > 1.3 * min(up[1], dn[1]):
            side = 1.0 if up[1] > dn[1] else -1.0
        elif abs(up[0] - dn[0]) > self.pr_ret:
            side = 1.0 if up[0] > dn[0] else -1.0
        else:
            side = -1.0
        self.elbow_side = side

    def _sh_rollout(self, q, v, side):
        """Short kinematic look-ahead for one escape side: damped least squares on the task plus
        the radial escape row (same law as _shoulder_bias), velocity box, joints parked at their
        limits drop out. Returns weighted progress along the command / commanded distance."""
        Wp = self.Wp
        c = Wp * v
        cn = float(np.linalg.norm(c))
        if cn < 1e-9:
            return 0.0
        ch = c / cn
        qr = q.copy()
        R0, p0, _, _ = self.fk.frames(qr)
        h, n = self.sh_roll_dt, self.sh_roll_n
        lam2 = self.sh_roll_lam ** 2
        for _ in range(n):
            R, pe, z, pj = self.fk.frames(qr)
            JW = self.fk.jac(pe, z, pj) * Wp[:, None]
            rho_s, rho, er, el, Jwc = self._shoulder_geom(z, pj)
            vl, vr = float(v[:3] @ el), float(v[:3] @ er)
            need = abs(vl) / (max(rho, 1e-6) * self.sh_w1)
            gate = _smooth((need - self.sh_need0) / self.sh_need_w) * _smooth(abs(vl) / self.sh_demand)
            A, b = JW, Wp * v
            gate *= _smooth(1.0 + side * vr / (self.sh_rfrac * abs(vl) + 1e-9))
            if gate > 0.0:
                rho_t = abs(vl) / self.sh_w1
                r = vr + side * min(self.sh_vr * abs(vl), self.sh_kr * max(rho_t - side * rho_s, 0.0))
                w = math.sqrt(self.mu_sh * gate)
                row = np.zeros(6)
                row[:3] = er @ Jwc
                A = np.vstack([A, w * row[None, :]])
                b = np.append(b, w * r)
            free = np.ones(6)
            for _k in range(2):
                Af = A * free[None, :]
                qd = free * np.linalg.solve(Af.T @ Af + lam2 * np.eye(6), Af.T @ b)
                out = ((qr >= self.hi - 1e-3) & (qd > 0)) | ((qr <= self.lo + 1e-3) & (qd < 0))
                if not np.any(out):
                    break
                free[out] = 0.0
            sc = float(np.max(np.abs(qd) / self.vmax))
            if sc > 1.0:
                qd /= sc
            qr = np.minimum(np.maximum(qr + qd * h, self.lo), self.hi)
        R1, p1, _, _ = self.fk.frames(qr)
        dx = Wp * np.concatenate([p1 - p0, _rot_log(R1 @ R0.T)])
        return float(dx @ ch) / (cn * h * n)

    def _sh_probe_side(self, q, z, J, v, vl, Jwc, er, S):
        """Two-sided probe for the shoulder escape side (+1: wrist centre toward +e_r): returns
        +/-1, or 0 when both sides are rejected (probe or no J1 room)."""
        # candidate joint directions moving the wrist centre along +/- e_r (J2/J3;
        # J1's own first-order tool motion would swamp the comparison) with the wrist
        # holding the tool orientation, so the tool moves exactly with the wrist
        # centre and a bent wrist's offset does not fake first-order progress
        c23 = np.linalg.lstsq(Jwc[:, 1:3], er, rcond=None)[0]
        dw = np.linalg.lstsq(J[3:, 3:], -(J[3:, 1:3] @ c23), rcond=1e-3)[0] if self.sh_hold else np.zeros(3)
        ds = []
        for sgn in (1.0, -1.0):
            dd = np.zeros(6)
            dd[1:3] = sgn * c23
            dd[3:] = sgn * dw
            dd /= max(np.linalg.norm(dd), 1e-9)
            ds.append(dd)
        c = self.Wm * v
        ch = c / max(np.linalg.norm(c), 1e-9)
        A_, B_ = self._probe_side(q, ds, ch, S)
        if A_ is None and B_ is None:
            return 0.0
        # side quality after the probe step. 'lever': |W J1(qp) . ch| (J1's buy on the
        # command); 'F': damped reachability of the command, sum (u_i.ch)^2 s_i^2/(s_i^2+e^2)
        # over the weighted Jacobian at qp; 'g4': none. The J1 direction the side needs
        # must have room.
        dw1 = np.linalg.lstsq(J[3:, 3:], -z[0], rcond=1e-3)[0] if self.sh_j1hold else None
        rooms = []
        for sgn, dd, res in ((1.0, ds[0], A_), (-1.0, ds[1], B_)):
            if res is None:
                rooms.append(None)
                continue
            Rp, pp, zp, pjp = self.fk.frames(q + self.pr_step * dd)
            lev = float((self.Wm[:3] * np.cross(zp[0], pp - pjp[0])) @ ch[:3]
                        + (self.Wm[3:] * zp[0]) @ ch[3:])
            if self.sh_crit == 'F':
                Up, Sp, _ = np.linalg.svd(self.fk.jac(pp, zp, pjp) * self.Wm[:, None])
                al = Up.T @ ch
                qual = float(np.sum(al ** 2 * Sp ** 2 / (Sp ** 2 + self.sh_feps ** 2)))
            else:
                qual = abs(lev)
            d1 = lev if self.sh_crit != 'g4' else vl * sgn
            r1 = (self.hi[0] - q[0]) if d1 > 0 else (q[0] - self.lo[0])
            if self.sh_j1hold:
                # J1 turning that way with the wrist holding the tool orientation:
                # J1 travel available before any joint of that motion hits a limit
                dj = np.zeros(6)
                dj[0] = math.copysign(1.0, d1)
                dj[3:] = dj[0] * dw1
                for i in range(3, 6):
                    if dj[i] > 0.05:
                        r1 = min(r1, (self.hi[i] - q[i]) / dj[i])
                    elif dj[i] < -0.05:
                        r1 = min(r1, (self.lo[i] - q[i]) / dj[i])
            rooms.append(None if r1 < self.sh_j1room else (res[0], min(res[1], r1), qual))
        A_, B_ = rooms
        if A_ is None and B_ is None:
            return 0.0
        if A_ is None or B_ is None:
            side = 1.0 if B_ is None else -1.0
        elif self.sh_crit == 'lever' and max(A_[2], B_[2]) > self.sh_lev * min(A_[2], B_[2]):
            side = 1.0 if A_[2] > B_[2] else -1.0
        elif self.sh_crit == 'F' and abs(A_[2] - B_[2]) > self.sh_ftol:
            side = 1.0 if A_[2] > B_[2] else -1.0
        elif abs(A_[0] - B_[0]) > self.pr_ret:          # second-order progress
            side = 1.0 if A_[0] > B_[0] else -1.0
        elif max(A_[1], B_[1]) > 1.3 * min(A_[1], B_[1]):  # headroom
            side = 1.0 if A_[1] > B_[1] else -1.0
        else:                                          # canonical
            side = 1.0
        return side

    def _shoulder_bias(self, q, z, pj, pe, J, v, S, H, g):
        """Shoulder escape. With the wrist centre (near) on the J1 axis, a lateral wrist-centre
        demand v_lat needs J1 at |v_lat|/rho: lost at rho = 0. The only recovery is to move the
        wrist centre radially (J2/J3) so J1 gets a lever. Adds the soft cost
            mu_sh * gate * (e_r . Jwc qd - r)^2,  r = side * min(sh_vr |v_lat|, sh_kr (rho_t - rho))
        with target radius rho_t = |v_lat| / sh_w1. Side: the current side once rho > sh_lock,
        else the two-sided probe (progress, near-singular sigma slopes, headroom incl. J1)."""
        rho_s, rho, er, el, Jwc = self._shoulder_geom(z, pj)
        wc = pj[4]
        # lateral wrist-centre demand of the stick (the w x r part, a rotation command's lever on
        # the 0.19 m tool offset, is only counted at sh_rot: giving it up translates the tool by
        # at most |w| 0.19 m/s, while an escape would move the wrist centre by ~|v_lat|/sh_w1)
        v_wc = v[:3] - self.sh_rot * np.cross(v[3:], pe - wc)
        vl = float(v_wc @ el)
        need = abs(vl) / (max(rho, 1e-6) * self.sh_w1)
        gate = _smooth((need - self.sh_need0) / self.sh_need_w) * _smooth(abs(vl) / self.sh_demand)
        if abs(rho_s) > self.sh_lock:
            self.sh_side = 0.0                  # clearly on one side: no latch needed
        if gate <= 0.0:
            return 0.0
        if abs(rho_s) > self.sh_lock:
            side = math.copysign(1.0, rho_s)
        else:
            side = self.sh_side
            if side == 0.0:
                if self.sh_roll:
                    # look-ahead per side (decides when the sides clearly differ)
                    pa, pb = self._sh_rollout(q, v, 1.0), self._sh_rollout(q, v, -1.0)
                    if abs(pa - pb) > self.sh_roll_tol:
                        side = 1.0 if pa > pb else -1.0
                if side == 0.0:
                    side = self._sh_probe_side(q, z, J, v, vl, Jwc, er, S)
                if side == 0.0:
                    return 0.0
                self.sh_side = side
        # J1 must be free to turn the way the lever needs, else the escape only adds off-motion
        j1 = math.copysign(1.0, vl * side)
        room1 = (self.hi[0] - q[0]) if j1 > 0 else (q[0] - self.lo[0])
        gate *= _smooth(room1 / self.sh_j1room)
        if gate <= 0.0:
            return 0.0
        # a commanded radial motion toward (and through) the axis is followed, not fought
        vr = float(v_wc @ er)
        gate *= _smooth(1.0 + side * vr / (self.sh_rfrac * abs(vl) + 1e-9))
        if gate <= 0.0:
            return 0.0
        rho_t = abs(vl) / self.sh_w1
        # target radial wrist-centre speed: the commanded radial component plus the escape
        r = vr + side * min(self.sh_vr * abs(vl), self.sh_kr * max(rho_t - side * rho_s, 0.0))
        row = np.zeros(6)
        row[:3] = er @ Jwc                      # radial wrist-centre velocity per joint rate
        w = self.mu_sh * gate
        H[:6, :6] += w * np.outer(row, row)
        g[:6] -= w * row * r
        return gate * r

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
        self._cmd_active = not released             # [ELBOW TRACK] read by _recentre
        if self._elbow_pending and not released:     # [ELBOW TRACK] hook: exact-stretch branch probe
            self._elbow_latch(q, v, Vt, S)
        sh = 0.0
        if self.sh_escape and not released:          # [ELBOW TRACK] hook: shoulder escape bias
            sh = self._shoulder_bias(q, z, pj, pe, J, v, S, H, g)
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
        self.info = dict(u=u, s_l=s_l, s_a=s_a, smin=float(S[-1]), gate=gate, need=need, r_sw=r_sw, act=act, sh=sh)
        return qn


def make_solver(kin, dt, **params):
    return QPServo(kin, dt, **params)
