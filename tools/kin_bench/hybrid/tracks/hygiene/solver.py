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
                 # --- [hygiene track] graft #2: stop, don't creep, at a pinned joint ---------
                 stop_creep=True,     # a pinned joint that makes the command infeasible -> stop, don't creep
                 stop_generic=False,  # also stop beyond u_stop0 with no joint pinned (costs chatter/shoulder)
                 u_stop0=1.0,         # generic: unwanted/along ratio where the stop ramp starts
                 u_stop1=2.0,         # ... and is complete
                 rho_stop=1e-3,       # residual rho multiplier once fully stopped
                 u_pin0=0.5,          # tighter ramp start while a joint is pinned at a position limit
                 u_pin1=0.65,         # ... and its end
                 pin_tol=0.02,        # rad: a joint this close to its limit, with that bound active, is pinned
                 pin_r0=0.30,         # pinned joint 'responsible' when the unwanted/along ratio it causes (u - u_free)
                 pin_r1=0.45,         #   exceeds pin_r0 (fully at pin_r1)
                 pin_sig=0.01,        # weighted singular value below which a direction counts as lost
                 pin_joints=(0, 1, 2, 3, 4, 5),  # joints whose position limit can trigger the stop
                 pin_probe=True,      # responsibility = u - u(pinned bounds freed) (one extra QP); else reach loss
                 # --- [hygiene track] graft #8: input hygiene ---------------------------------
                 hygiene=True,        # non-finite/absurd twist = release; ramp an out-of-range q back in
                 twist_max=50.0,      # |twist component| above this (m/s, rad/s) is treated as invalid
                 a_oor=8.0,           # rad/s^2 accel/decel of the out-of-range recovery ramp
                 v_oor=1.0,           # rad/s cap of the out-of-range recovery speed
                 oor_margin=0.005,    # rad, recovery target sits this far inside the URDF limit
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
        # [hygiene track]
        self.stop_creep, self.u_stop0, self.u_stop1, self.rho_stop = stop_creep, u_stop0, u_stop1, rho_stop
        self.u_pin0, self.u_pin1, self.pin_tol = u_pin0, u_pin1, pin_tol
        self.stop_generic, self.pin_r0, self.pin_r1, self.pin_sig = stop_generic, pin_r0, pin_r1, pin_sig
        self.pin_joints = tuple(int(i) for i in pin_joints)
        self.pin_probe = pin_probe
        self.hygiene, self.twist_max = hygiene, twist_max
        self.a_oor, self.v_oor, self.oor_margin = a_oor, v_oor, oor_margin
        self.n0 = np.array([0, 0, 0, 1, 0, -1], float) / math.sqrt(2.0)
        self.C = np.vstack([np.eye(8), -np.eye(8)])
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------
    def reset(self, q0):
        q0 = np.asarray(q0, float).reshape(6)
        if self.hygiene and not np.all(np.isfinite(q0)):     # [hygiene] never latch a NaN pose
            q0 = np.where(np.isfinite(q0), q0, 0.0)
            q0 = np.clip(q0, self.kin.lower, self.kin.upper)
        R, pe, _, _ = self.fk.frames(q0)
        self.p_ref, self.R_ref = pe.copy(), R.copy()
        self.qd_prev = np.zeros(6)
        self.sw_dir = 0.0
        self.elbow_side = 1.0 if q0[2] > self.elbow_q3 else -1.0
        # [hygiene] diagnostics live in self.diag (fixed-size dict, overwritten every tick);
        # self.info is the public method info(). Do NOT assign self.info = ... anywhere.
        self.diag = {}
        self.q_last = q0.copy()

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
        if self.hygiene:                                   # [hygiene] hook: ramp an out-of-range q back in
            return self._oor_guard(q, lb2, ub2)
        lb2 = np.maximum(lb2, (self.kin.lower - q) / dt)
        ub2 = np.minimum(ub2, (self.kin.upper - q) / dt)
        lb2 = np.minimum(lb2, ub2)
        return lb2, ub2

    # ------------------------------------------------------------------
    # [hygiene track] graft #8: out-of-range input q
    # ------------------------------------------------------------------
    def _oor_guard(self, q, lb2, ub2):
        """Hard URDF guard that tolerates an input q outside the limits (resync, bad q0).

        Inside the limits it is the original guard (limit - q)/dt. A joint outside is never
        moved further out, and is driven back in on a braking profile (accel a_oor, speed
        <= v_oor) toward a target oor_margin inside the limit: never clipped in one tick."""
        dt, lo_h, hi_h = self.dt, self.kin.lower, self.kin.upper
        lb_in, ub_in = lb2, ub2                           # velocity/damper/accel box (already <= 0 outward)
        lb2 = np.maximum(lb2, (lo_h - q) / dt)
        ub2 = np.minimum(ub2, (hi_h - q) / dt)
        for i in np.where((q > hi_h + 1e-9) | (q < lo_h - 1e-9))[0]:
            sg = 1.0 if q[i] > hi_h[i] else -1.0          # +1: above upper, must move down
            d = (q[i] - (hi_h[i] - self.oor_margin)) if sg > 0 else ((lo_h[i] + self.oor_margin) - q[i])
            v_in = min(self.v_oor, self._vlim(d, self.a_oor),
                       max(0.0, -sg * self.qd_prev[i]) + self.a_oor * dt)
            if sg > 0:                                    # replaces the one-tick snap (hi - q)/dt
                ub2[i] = min(ub_in[i], 0.0, -v_in)
                lb2[i] = lb_in[i]
            else:
                lb2[i] = max(lb_in[i], 0.0, v_in)
                ub2[i] = ub_in[i]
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
    def step(self, q, twist):
        q = np.asarray(q, float).reshape(6)
        v = np.asarray(twist, float).reshape(6)
        dt = self.dt
        bad_tw = False
        self._fstop, self._pin, self._resp = 1.0, [], 0.0   # [hygiene] per-tick graft-#2 state (info())
        self._qdp_in = self.qd_prev.copy()                  # [hygiene] rate memory at tick start (info())
        if self.hygiene:                                   # [hygiene] hook: sanitize inputs
            q, v, bad_tw = self._sanitize(q, v)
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
                if self.stop_creep:      # [hygiene] hook, graft #2: infeasible -> stop, don't creep
                    f *= self._stop_factor(u, x, lb, ub, q, JW, wl, wa,
                                           (H, g, C, d, nl, na, lambda xx: self._unwanted_ratio(Wp * (J @ xx[:6] - fb), wl, wa)))
                x, act = solve(f)
        qd = x[:6]
        s_l, s_a = float(x[6]), float(x[7])
        if self.hygiene:   # [hygiene] hook: an out-of-range q is ramped in by _oor_guard, never snapped
            qn = np.clip(q + qd * dt, np.minimum(self.kin.lower, q), np.maximum(self.kin.upper, q))
        else:
            qn = np.clip(q + qd * dt, self.kin.lower, self.kin.upper)
        self.qd_prev = (qn - q) / dt
        if not released:
            # reference advances by the scaled command plus beta x the deliberate residual the
            # QP chose to accept (J qd - S v); beta = 1 means CLIK only fights integration error.
            sv = np.concatenate([s_l * v[:3], s_a * v[3:]])
            adv = sv + self.beta_ref * (J @ qd - sv - fb)
            self.p_ref = self.p_ref + adv[:3] * dt
            self.R_ref = _rot_exp(adv[3:] * dt) @ self.R_ref
        # [hygiene] hook: fixed-size diagnostics, overwritten every tick (read via info())
        self.diag = dict(u=u, s_l=s_l, s_a=s_a, smin=float(S[-1]), gate=gate, need=need, r_sw=r_sw, act=act,
                         q=q, qd=qd, lb=lb, ub=ub, released=released, bad_twist=bad_tw)
        if self.hygiene:
            self._guard_state(qn, pe, R)
        return qn

    # ------------------------------------------------------------------
    # [hygiene track] graft #2 + #8 helpers (new methods only)
    # ------------------------------------------------------------------
    def _pinned(self, x, lb, ub, q):
        """Joints whose position bound is active in the first solve while sitting at the limit."""
        pin = []
        for i in self.pin_joints:
            if x[i] >= ub[i] - 1e-6 and self.hi[i] - q[i] < self.pin_tol:
                pin.append((i, 1))
            elif x[i] <= lb[i] + 1e-6 and q[i] - self.lo[i] < self.pin_tol:
                pin.append((i, -1))
        return pin

    def _reach_loss(self, JWc, t):
        """|part of t outside the (numerically) reachable span of the columns JWc| / |t|."""
        Uc, Sc, _ = np.linalg.svd(JWc, full_matrices=False)
        Uk = Uc[:, Sc > self.pin_sig]
        return float(np.linalg.norm(t - Uk @ (Uk.T @ t))) / max(float(np.linalg.norm(t)), 1e-12)

    def _free_probe(self, pin, lb, ub, qp):
        """u of the first (scale 1) solve with the pinned joints' position bounds opened to
        the velocity box: the unwanted motion that would remain WITHOUT the pin."""
        H, g, C, d, nl, na, ufun = qp
        Hs, gs = H.copy(), g.copy()
        cl, ca = self.rho_l * nl + 1e-9, self.rho_a * na + 1e-9
        Hs[6, 6] += cl
        gs[6] -= cl
        Hs[7, 7] += ca
        gs[7] -= ca
        d = d.copy()
        for i, sg in pin:
            if sg > 0:
                d[8 + i] = -max(ub[i], self.vmax[i])
            else:
                d[i] = min(lb[i], -self.vmax[i])
        x, _, ok = solve_qp(Hs, gs, C, d)
        if not ok or not np.all(np.isfinite(x)):
            return None
        return ufun(x)

    def _stop_factor(self, u, x, lb, ub, q, JW, wl, wa, qp=None):
        """rho multiplier for graft #2: 1 = keep the base behaviour, -> rho_stop = stop (C1 ramps).

        Pinned (a joint sits on its position limit with that bound active) AND responsible
        (pin_probe: the unwanted/along ratio the pin causes, u - u_free, exceeds pin_r0..pin_r1,
        where u_free re-solves with the pinned bounds opened; else: freeing it would put the
        command back in reach, reach-loss difference > pin_r0..pin_r1) AND unwanted/along >
        u_pin0..u_pin1: the residual is structural, so the slow-down reward vanishes and the
        QP stands still instead of creeping sideways. Responsibility keeps lost-rank cases
        whose sideways motion is NOT caused by the pin (boot corner, singular wrist) on the base
        behaviour. stop_generic adds a u_stop0..u_stop1 ramp with nothing pinned."""
        self._pin = self._pinned(x, lb, ub, q)
        f = 1.0
        if self._pin:
            g_u = _smooth((u - self.u_pin0) / max(self.u_pin1 - self.u_pin0, 1e-9))
            if g_u > 0.0:
                if self.pin_probe and qp is not None:
                    uf = self._free_probe(self._pin, lb, ub, qp)
                    resp = 0.0 if uf is None else u - uf
                else:
                    t = np.concatenate([wl, wa])
                    free = [i for i in range(6) if all(i != j for j, _ in self._pin)]
                    resp = self._reach_loss(JW[:, free], t) - self._reach_loss(JW, t)
                self._resp = resp
                g = _smooth((resp - self.pin_r0) / max(self.pin_r1 - self.pin_r0, 1e-9)) * g_u
                f = 1.0 - (1.0 - self.rho_stop) * g
        if self.stop_generic:
            f = min(f, 1.0 - (1.0 - self.rho_stop) * _smooth((u - self.u_stop0) / max(self.u_stop1 - self.u_stop0, 1e-9)))
        self._fstop = f
        return f

    def _sanitize(self, q, v):
        """Returns (q, v, bad_twist). A non-finite or absurd twist is a release (zero twist):
        the solver brakes within its acceleration box. A non-finite q cannot be servoed: the
        solver continues from its own last output (open loop, that IS the commanded pose) as a
        release, so it brakes instead of freezing in one tick."""
        bad = self._bad_q = not bool(np.all(np.isfinite(q)))
        if bad:
            q = self.q_last.copy()
        if bad or not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > self.twist_max:
            v = np.zeros(6)
            bad = True
        return q, v, bad

    def _guard_state(self, qn, pe, R):
        """Never let a bad tick poison the internal state (reference, rate memory, last q)."""
        if not (np.all(np.isfinite(self.p_ref)) and np.all(np.isfinite(self.R_ref))):
            self.p_ref, self.R_ref = pe.copy(), R.copy()
        if not np.all(np.isfinite(self.qd_prev)):
            self.qd_prev = np.zeros(6)
        if np.all(np.isfinite(qn)):
            self.q_last = qn.copy()

    _KIND_RANK = {'out of range': 0, 'position': 1, 'elbow': 2, 'velocity': 4, 'accel': 5, 'guard': 1}

    def _bound_kind(self, i, side, q, qdp):
        """Which of the stacked bounds set this (joint, side) limit. Recomputed lazily for info()."""
        lo_h, hi_h, dt = self.kin.lower, self.kin.upper, self.dt
        if (side > 0 and q[i] < lo_h[i] - 1e-9) or (side < 0 and q[i] > hi_h[i] + 1e-9):
            return 'out of range'
        cand = [('velocity', self.vmax[i]),
                ('position', self._vlim((self.hi[i] - q[i]) if side > 0 else (q[i] - self.lo[i]), self.a_lim)),
                ('guard', ((hi_h[i] - q[i]) if side > 0 else (q[i] - lo_h[i])) / dt),
                ('accel', side * qdp[i] + self.amax * dt)]
        if i == 2 and ((side > 0) == (self.elbow_side < 0)):
            dd = (self.elbow_q3 - self.elbow_margin - q[2]) if side > 0 else (q[2] - self.elbow_q3 - self.elbow_margin)
            cand.append(('elbow', self._vlim(dd, self.a_elb)))
        return min(cand, key=lambda c: c[1])[0]

    def info(self):
        """Cheap status for the node's status topic (computed on demand from the last tick).

        keys: s_lin, s_ang, unwanted_ratio, swing_gate (0..1) / swing_on, sigma_min,
              active_bounds [{joint (1-based), bound '+'/'-', kind}], active_ids ['J6+:position'],
              stopped_infeasible (graft #2 fired), bad_twist, limiting (human-readable)."""
        d = self.diag
        out = dict(s_lin=float(d.get('s_l', 1.0)), s_ang=float(d.get('s_a', 1.0)),
                   unwanted_ratio=float(d.get('u', 0.0)), swing_gate=float(d.get('gate', 0.0)),
                   swing_on=bool(d.get('gate', 0.0) > 0.0), sigma_min=float(d.get('smin', float('nan'))),
                   released=bool(d.get('released', True)), bad_twist=bool(d.get('bad_twist', False)),
                   active_bounds=[], active_ids=[], stopped_infeasible=False, limiting='idle')
        out['bad_q'] = bool(getattr(self, '_bad_q', False))
        if 'qd' not in d:
            return out
        q, qd, lb, ub = d['q'], d['qd'], d['lb'], d['ub']
        qdp = getattr(self, '_qdp_in', np.zeros(6))
        act = []
        for i in range(6):
            for side, hit in ((1, qd[i] >= ub[i] - 1e-6 and ub[i] < self.vmax[i] - 1e-6 or qd[i] >= self.vmax[i] - 1e-6),
                              (-1, qd[i] <= lb[i] + 1e-6 and lb[i] > -self.vmax[i] + 1e-6 or qd[i] <= -self.vmax[i] + 1e-6)):
                if hit:
                    k = self._bound_kind(i, side, q, qdp)
                    act.append(dict(joint=i + 1, bound='+' if side > 0 else '-', kind=k))
        out['active_bounds'] = act
        out['active_ids'] = [f"J{a['joint']}{a['bound']}:{a['kind']}" for a in act]
        out['stopped_infeasible'] = bool(getattr(self, '_fstop', 1.0) < 0.5 and not out['released'])
        out['pinned'] = [f"J{i + 1}{'+' if sg > 0 else '-'}" for i, sg in getattr(self, '_pin', [])]
        out['pin_responsibility'] = float(getattr(self, '_resp', 0.0))
        out['limiting'] = self._limiting(out, q, act)
        return out

    def _limiting(self, out, q, act):
        if out['bad_q']:
            return 'invalid joint state: braking from last command'
        if out['bad_twist']:
            return 'invalid twist: treated as release'
        for j in range(6):
            if q[j] > self.kin.upper[j] + 1e-9 or q[j] < self.kin.lower[j] - 1e-9:
                return f"J{j + 1} outside {'+' if q[j] > self.kin.upper[j] else '-'}limit: recovering"
        if out['released']:
            return 'braking' if float(np.max(np.abs(self.diag['qd']))) > 1e-3 else 'idle'
        slowed = min(out['s_lin'], out['s_ang']) < 0.98
        if not (slowed or out['stopped_infeasible'] or out['swing_on']):
            return 'ok'
        pre = 'blocked: ' if out['stopped_infeasible'] else ('slowed: ' if slowed else '')
        pos = [a for a in act if a['kind'] in ('position', 'guard', 'elbow')]
        if pos:
            a = min(pos, key=lambda a: self._KIND_RANK[a['kind']])
            if a['kind'] == 'elbow':
                return pre + 'elbow stretched'
            j = a['joint'] - 1
            near = (self.kin.upper[j] - q[j]) if a['bound'] == '+' else (q[j] - self.kin.lower[j])
            return pre + f"J{a['joint']} {'at' if near < 0.02 else 'near'} {a['bound']}limit"
        if out['swing_on']:
            return pre + 'wrist straight: reconfiguring'
        if abs(math.sin(q[4])) < 0.1:
            return pre + 'wrist straight'
        if abs(q[2] - self.elbow_q3) < 0.15:
            return pre + 'elbow stretched'
        _, _, z, pj = self.fk.frames(q)
        wc = pj[4] - pj[0]
        if np.linalg.norm(wc - (wc @ z[0]) * z[0]) < 0.05:
            return pre + 'shoulder singularity'
        sp = [a for a in act if a['kind'] in ('velocity', 'accel')]
        if sp:
            return pre + f"J{sp[0]['joint']} {'speed' if sp[0]['kind'] == 'velocity' else 'accel'} limit"
        return pre + 'near singular'


def make_solver(kin, dt, **params):
    return QPServo(kin, dt, **params)
