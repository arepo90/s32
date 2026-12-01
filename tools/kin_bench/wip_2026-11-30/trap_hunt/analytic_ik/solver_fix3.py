"""analytic_ik: resolved-pose joystick servo on a closed-form spherical-wrist IK.

Each 10 ms tick:
  1. LEAD (anti-windup). The stick twist is integrated into a target pose kept as a
     lead l = target (-) current pose (6-vector, base frame, weighted metric W =
     diag(1,1,1,L,L,L)). Every tick the lead is projected onto the CURRENT command
     direction and clipped to [0, tau*|c| + |c|dt] (orthogonal leash 0 by default), so the
     target never runs into the unreachable set, never pulls sideways, and collapses to
     the current pose when the stick is released. When the chosen step was a projection
     (limit / reach shell) the lead is dropped entirely.
  2. TARGET(f) = current pose (+) f*l, solved by the EXACT closed-form IK below. Branch =
     the one continuous with the current q (elbow side kept, J1 mod pi nearest -- both J1
     branches tried near the shoulder singularity --, wrist branch nearest inside limits,
     min-norm J4/J6 split at J5 = 0). Unreachable targets are projected (reach shell with
     a 4 mm margin, joint clamps, closed-form wrist refit).
  3. LINE SEARCH on f in [0,1]: the largest f whose joint step fits the velocity limit.
     The Cartesian path stays straight even where the IK solution moves fast (near
     singularities): the arm slows down instead of leaving the commanded line.
  4. PROJECTED steps (target outside limits / reach): candidates = closed-form refit,
     plain clip (the limited joint just stops) and a bounded weighted LS step; each is
     FK-checked and gated by direction (global cos, per-channel cos, channel-wise Thales
     'no added motion' test). Mostly-unwanted motion -> the arm stops instead.
  5. RECONFIGURATION: if no f makes useful progress (J5 = 0 with a rotation about the lost
     axis a4 x a5, or the wrist centre on the J1 axis with a sideways command), step toward
     the IK of an infinitesimal target: either the joint-space chord or a 'lead joint at
     full speed + others re-solved to HOLD the pose' (null motion); accepted only if its
     FK-predicted off-direction motion is small.
  6. Braking toward the IK goal (|v| <= sqrt(2 a d)), uniform acceleration limit, joint-limit
     braking (uniform + per-joint safety), velocity cap, hard clamp.

Contract: make_solver(kin, dt, **params) -> obj with reset(q0) and step(q, twist).
Pure Python + numpy (scalar math on the hot path for speed).
"""

import math

import numpy as np

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------- 3x3 scalar helpers
# Matrices are flat 9-lists, row major.
def mmul(A, B):
    a0, a1, a2, a3, a4, a5, a6, a7, a8 = A
    b0, b1, b2, b3, b4, b5, b6, b7, b8 = B
    return [a0 * b0 + a1 * b3 + a2 * b6, a0 * b1 + a1 * b4 + a2 * b7, a0 * b2 + a1 * b5 + a2 * b8,
            a3 * b0 + a4 * b3 + a5 * b6, a3 * b1 + a4 * b4 + a5 * b7, a3 * b2 + a4 * b5 + a5 * b8,
            a6 * b0 + a7 * b3 + a8 * b6, a6 * b1 + a7 * b4 + a8 * b7, a6 * b2 + a7 * b5 + a8 * b8]


def mT(A):
    return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]


def mv(A, v):
    x, y, z = v
    return [A[0] * x + A[1] * y + A[2] * z, A[3] * x + A[4] * y + A[5] * z, A[6] * x + A[7] * y + A[8] * z]


def rod(ax, th):
    x, y, z = ax
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    return [c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C]


def rlog(R):
    c = (R[0] + R[4] + R[8] - 1.0) * 0.5
    c = 1.0 if c > 1.0 else (-1.0 if c < -1.0 else c)
    th = math.acos(c)
    vx, vy, vz = R[7] - R[5], R[2] - R[6], R[3] - R[1]
    if th < 1e-7:
        return [0.5 * vx, 0.5 * vy, 0.5 * vz]
    if math.pi - th < 1e-4:
        d = [(R[0] + 1) * 0.5, (R[4] + 1) * 0.5, (R[8] + 1) * 0.5]
        k = d.index(max(d))
        col = [(R[k] + (1.0 if k == 0 else 0.0)) * 0.5, (R[3 + k] + (1.0 if k == 1 else 0.0)) * 0.5,
               (R[6 + k] + (1.0 if k == 2 else 0.0)) * 0.5]
        n = math.sqrt(max(d[k], 1e-12))
        ax = [col[0] / n, col[1] / n, col[2] / n]
        if ax[0] * vx + ax[1] * vy + ax[2] * vz < 0:
            ax = [-ax[0], -ax[1], -ax[2]]
        return [ax[0] * th, ax[1] * th, ax[2] * th]
    k = th / (2.0 * math.sin(th))
    return [k * vx, k * vy, k * vz]


def rexp(w):
    th = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if th < 1e-12:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return rod((w[0] / th, w[1] / th, w[2] / th), th)


def wrap_near(x, ref):
    return x + TWO_PI * round((ref - x) / TWO_PI)


def clampf(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def Rz(t):
    c, s = math.cos(t), math.sin(t)
    return [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]


def Ry(t):
    c, s = math.cos(t), math.sin(t)
    return [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]


# --------------------------------------------------------------------- kinematics
class FastKin:
    """Product-of-exponentials FK / Jacobian, built from (and identical to) bench ArmKin."""

    def __init__(self, kin):
        T0, z, p = kin.frames(np.zeros(6))
        self.z = [tuple(float(v) for v in zi) for zi in z]
        self.p = [[float(v) for v in pi] for pi in p]
        self.M_R = [float(v) for v in np.asarray(T0)[:3, :3].ravel()]
        self.M_t = [float(v) for v in np.asarray(T0)[:3, 3]]
        self.lower = [float(v) for v in kin.lower]
        self.upper = [float(v) for v in kin.upper]

    def fk(self, q):
        R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        t = [0.0, 0.0, 0.0]
        for i in range(6):
            Ri = rod(self.z[i], q[i])
            pi = self.p[i]
            rp = mv(Ri, pi)
            ti = mv(R, [pi[0] - rp[0], pi[1] - rp[1], pi[2] - rp[2]])
            t = [t[0] + ti[0], t[1] + ti[1], t[2] + ti[2]]
            R = mmul(R, Ri)
        pm = mv(R, self.M_t)
        return mmul(R, self.M_R), [pm[0] + t[0], pm[1] + t[1], pm[2] + t[2]]

    def pos_jac3(self, q, pe):
        """3x3 linear-velocity Jacobian of the Link6 origin w.r.t. q1..q3."""
        R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        t = [0.0, 0.0, 0.0]
        J = np.empty((3, 3))
        for i in range(3):
            zi = mv(R, self.z[i])
            pr = mv(R, self.p[i])
            r = [pe[0] - pr[0] - t[0], pe[1] - pr[1] - t[1], pe[2] - pr[2] - t[2]]
            J[0, i] = zi[1] * r[2] - zi[2] * r[1]
            J[1, i] = zi[2] * r[0] - zi[0] * r[2]
            J[2, i] = zi[0] * r[1] - zi[1] * r[0]
            Ri = rod(self.z[i], q[i])
            pi = self.p[i]
            rp = mv(Ri, pi)
            ti = mv(R, [pi[0] - rp[0], pi[1] - rp[1], pi[2] - rp[2]])
            t = [t[0] + ti[0], t[1] + ti[1], t[2] + ti[2]]
            R = mmul(R, Ri)
        return J

    def fk_jac(self, q):
        """(R, p, J): J = 6x6 geometric Jacobian [v; w] at the Link6 origin (numpy array)."""
        R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        t = [0.0, 0.0, 0.0]
        zs, ps = [], []
        for i in range(6):
            zs.append(mv(R, self.z[i]))
            pr = mv(R, self.p[i])
            ps.append((pr[0] + t[0], pr[1] + t[1], pr[2] + t[2]))
            Ri = rod(self.z[i], q[i])
            pi = self.p[i]
            rp = mv(Ri, pi)
            ti = mv(R, [pi[0] - rp[0], pi[1] - rp[1], pi[2] - rp[2]])
            t = [t[0] + ti[0], t[1] + ti[1], t[2] + ti[2]]
            R = mmul(R, Ri)
        pm = mv(R, self.M_t)
        pe = (pm[0] + t[0], pm[1] + t[1], pm[2] + t[2])
        rows = [[0.0] * 6 for _ in range(6)]
        for i in range(6):
            z, pp = zs[i], ps[i]
            rx, ry, rz = pe[0] - pp[0], pe[1] - pp[1], pe[2] - pp[2]
            rows[0][i] = z[1] * rz - z[2] * ry
            rows[1][i] = z[2] * rx - z[0] * rz
            rows[2][i] = z[0] * ry - z[1] * rx
            rows[3][i], rows[4][i], rows[5][i] = z[0], z[1], z[2]
        return mmul(R, self.M_R), list(pe), np.array(rows)


class SphericalIK:
    """EXACT closed-form IK for the dicerox arm (Paden-Kahan subproblems on the real URDF
    axes, so the 3-deg J2 tilt, 3.7-deg J3 yaw, 24 mm offset and pi-rounding are exact),
    with projection onto the reachable set.

    Position: J1/J2 axes intersect at p2, J2 || J3.
        wc - p2 = Rot(z1,q1) Rot(z2,q2) u(q3),  u(q3) = (p3-p2) + Rot(z3,q3)(wc0-p3)
        |u(q3)|^2 = K + Rr cos(q3 - phi)  -> q3 = phi -/+ acos(...)  (elbow side kept)
        (q1, q2): Paden-Kahan subproblem 2 (two intersecting axes), 2 shoulder branches.
    Wrist: z4 == z6 = a, z5 = b (a.b = 3.7e-6, handled exactly):
        Q = R03^T R R0^T = Rot(a,q4) Rot(b,q5) Rot(a,q6)
        a.(Q a) = (a.b)^2 + cos q5 (1-(a.b)^2), |sin q5| = |a x Q a| (to 1e-11) -> +/- q5
        q4 = SP1(a: R5 a -> Q a),  q6 = SP1(a: Q^T a -> R5^T a)
        q5 ~ 0: only q4+q6 observable -> minimum-norm continuous split inside the limits.
    """

    def __init__(self, fkin, reach_margin=0.004, shoulder_eps=1e-7, wrist_eps=1e-7, shoulder_amb=0.5, **_):
        self.k = fkin
        self.shoulder_amb = shoulder_amb
        self.shoulder_alt = None
        z, p = fkin.z, fkin.p
        self.lo, self.hi = fkin.lower, fkin.upper
        self.p2, self.p3 = p[1], p[2]
        self.z1, self.z2, self.z3 = z[0], z[1], z[2]
        self.a, self.b = z[3], z[4]
        self.wc0 = p[4]
        MR, Mt = fkin.M_R, fkin.M_t
        self.R0T = mT(MR)
        self.w6 = mv(mT(MR), [self.wc0[i] - Mt[i] for i in range(3)])   # wrist centre in Link6 frame (q6=0)
        # The J4/J6 axes miss the J5 origin by ~1 um. To stay EXACT (IK(FK(q)) == q to 1e-12,
        # which the singular-wrist split relies on) the decoupling uses the q4/q6 dependence
        # of the wrist centre: w6(q6) = Rot(ax6, -q6) w6(0), b(q4) = (p4-p3) + Rot(z4,q4)(wc0-p4).
        self.ax6 = mv(mT(MR), list(z[5]))
        self.p4 = p[3]
        self.z4 = z[3]
        av = np.array(self.p3) - np.array(self.p2)
        bv = np.array(self.wc0) - np.array(self.p3)
        z3 = np.array(self.z3)
        bpar = (bv @ z3) * z3
        bperp = bv - bpar
        self.K = float(av @ av + bv @ bv + 2.0 * (av @ bpar))
        A = 2.0 * float(av @ bperp)
        Bc = 2.0 * float(av @ np.cross(z3, bperp))
        self.Rr = math.hypot(A, Bc)
        self.phi = math.atan2(Bc, A)               # q3 at full stretch (2.9729)
        self.dmax = math.sqrt(self.K + self.Rr)
        self.a_vec, self.b_vec = av.tolist(), bv.tolist()
        z1, z2 = np.array(self.z1), np.array(self.z2)
        self.d12 = float(z1 @ z2)
        self.z1xz2 = np.cross(z1, z2).tolist()
        self.n12sq = float(np.cross(z1, z2) @ np.cross(z1, z2))
        a, b = np.array(self.a), np.array(self.b)
        self.ab = float(a @ b)
        bp = b - (b @ a) * a
        self.e_perp = (bp / np.linalg.norm(bp)).tolist()   # reference vector _|_ a for the singular split
        # canonical ZYZ basis (only used by the limit projection)
        y = bp / np.linalg.norm(bp)
        self.B = [float(v) for v in np.vstack([np.cross(y, a), y, a]).ravel()]
        self.reach_margin = reach_margin
        self.shoulder_eps = shoulder_eps
        self.wrist_eps = wrist_eps
        self.force_flip = False
        self.force_elbow = False

    def dist_of_q3(self, q3):
        return math.sqrt(max(self.K + self.Rr * math.cos(q3 - self.phi), 0.0))

    @staticmethod
    def sp1(w, x, y):
        """Paden-Kahan subproblem 1: angle about unit axis w rotating x onto y (projected)."""
        wx = w[0] * x[0] + w[1] * x[1] + w[2] * x[2]
        wy = w[0] * y[0] + w[1] * y[1] + w[2] * y[2]
        xp = [x[0] - wx * w[0], x[1] - wx * w[1], x[2] - wx * w[2]]
        yp = [y[0] - wy * w[0], y[1] - wy * w[1], y[2] - wy * w[2]]
        cx = [xp[1] * yp[2] - xp[2] * yp[1], xp[2] * yp[0] - xp[0] * yp[2], xp[0] * yp[1] - xp[1] * yp[0]]
        return math.atan2(w[0] * cx[0] + w[1] * cx[1] + w[2] * cx[2],
                          xp[0] * yp[0] + xp[1] * yp[1] + xp[2] * yp[2])

    # ------------------------------------------------------------ position
    def _arm_consts(self, q4):
        """Law-of-cosines constants |u(q3)|^2 = K + Rr cos(q3 - phi) for a given q4."""
        r = mv(rod(self.z4, q4), [self.wc0[i] - self.p4[i] for i in range(3)])
        b = [self.p4[i] - self.p3[i] + r[i] for i in range(3)]
        a, z3 = self.a_vec, self.z3
        bz = b[0] * z3[0] + b[1] * z3[1] + b[2] * z3[2]
        bperp = [b[i] - bz * z3[i] for i in range(3)]
        ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        K = a[0] ** 2 + a[1] ** 2 + a[2] ** 2 + b[0] ** 2 + b[1] ** 2 + b[2] ** 2 + 2.0 * (ab - (a[0] * bperp[0] + a[1] * bperp[1] + a[2] * bperp[2]))
        A = 2.0 * (a[0] * bperp[0] + a[1] * bperp[1] + a[2] * bperp[2])
        zc = [z3[1] * bperp[2] - z3[2] * bperp[1], z3[2] * bperp[0] - z3[0] * bperp[2], z3[0] * bperp[1] - z3[1] * bperp[0]]
        Bc = 2.0 * (a[0] * zc[0] + a[1] * zc[1] + a[2] * zc[2])
        return K, math.hypot(A, Bc), math.atan2(Bc, A), b

    def position(self, wc, qc, q4=None, shoulder_pick=None):
        lo, hi = self.lo, self.hi
        self.shoulder_alt = None
        if q4 is None:
            K, Rr, phi, bvec = self.K, self.Rr, self.phi, self.b_vec
        else:
            K, Rr, phi, bvec = self._arm_consts(q4)
        v = [wc[0] - self.p2[0], wc[1] - self.p2[1], wc[2] - self.p2[2]]
        d = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        flipped = qc[2] > phi
        if self.force_elbow:
            flipped = not flipped          # through-stretch branch (other elbow side)
        d_now = math.sqrt(max(K + Rr * math.cos(qc[2] - phi), 0.0))
        dmax = math.sqrt(K + Rr)
        d_hi = max(dmax - self.reach_margin, min(d_now, dmax - 1e-9))
        q3l = hi[2] if flipped else lo[2]
        d_lo = min(math.sqrt(max(K + Rr * math.cos(q3l - phi), 0.0)), d_now)
        clamped = False
        if d > d_hi or d < d_lo:
            dn = d_hi if d > d_hi else d_lo
            s = dn / max(d, 1e-12)
            v = [v[0] * s, v[1] * s, v[2] * s]
            d = dn
            clamped = True
        x = clampf((d * d - K) / Rr, -1.0, 1.0)
        dq3 = math.acos(x)
        q3 = phi + dq3 if flipped else phi - dq3
        if q3 < lo[2] or q3 > hi[2]:
            q3 = clampf(q3, lo[2], hi[2])
            clamped = True
        bb = mv(rod(self.z3, q3), bvec)
        u = [self.a_vec[0] + bb[0], self.a_vec[1] + bb[1], self.a_vec[2] + bb[2]]
        z1, z2, d12 = self.z1, self.z2, self.d12
        z1v = z1[0] * v[0] + z1[1] * v[1] + z1[2] * v[2]
        rxy2 = d * d - z1v * z1v
        if rxy2 < self.shoulder_eps ** 2:
            q1 = qc[0]                       # shoulder singular: q1 unobservable, hold it
        else:
            # Paden-Kahan subproblem 2: c = Rot(z2,q2) u = Rot(z1,-q1) v
            z2u = z2[0] * u[0] + z2[1] * u[1] + z2[2] * u[2]
            den = d12 * d12 - 1.0
            al = (d12 * z2u - z1v) / den
            be = (d12 * z1v - z2u) / den
            uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
            g2 = (uu - al * al - be * be - 2.0 * al * be * d12) / self.n12sq
            g = math.sqrt(g2) if g2 > 0.0 else 0.0
            opts = []
            for sg in (1.0, -1.0):
                c = [al * z1[i] + be * z2[i] + sg * g * self.z1xz2[i] for i in range(3)]
                t1 = wrap_near(self.sp1(z1, c, v), qc[0])
                cost = abs(t1 - qc[0]) + (10.0 if (t1 < lo[0] - 0.05 or t1 > hi[0] + 0.05) else 0.0)
                opts.append((cost, t1, sg))
            if shoulder_pick is not None:
                q1 = opts[0][1] if shoulder_pick > 0 else opts[1][1]
            else:
                o = min(opts)
                q1 = o[1]
                # near the shoulder singularity both J1 branches can be ~equally far: let the
                # caller try the other one too (the wrist may only be able to compensate one)
                if abs(opts[0][0] - opts[1][0]) < self.shoulder_amb:
                    self.shoulder_alt = -o[2]
        if q1 < lo[0] or q1 > hi[0]:
            q1 = clampf(q1, lo[0], hi[0])
            clamped = True
        c = mv(rod(z1, -q1), v)
        q2 = wrap_near(self.sp1(z2, u, c), qc[1])
        if q2 < lo[1] or q2 > hi[1]:
            q2 = clampf(q2, lo[1], hi[1])
            clamped = True
        return [q1, q2, q3], clamped

    # ------------------------------------------------------------ wrist
    def wrist_Q(self, qa, R):
        R03 = mmul(mmul(rod(self.z1, qa[0]), rod(self.z2, qa[1])), rod(self.z3, qa[2]))
        return mmul(mmul(mT(R03), R), self.R0T)

    def wrist(self, Q, qc):
        lo, hi = self.lo, self.hi
        a, b, ab = self.a, self.b, self.ab
        a0, g0 = qc[3], qc[5]
        x = mv(Q, a)
        ax = a[0] * x[0] + a[1] * x[1] + a[2] * x[2]
        cr = [a[1] * x[2] - a[2] * x[1], a[2] * x[0] - a[0] * x[2], a[0] * x[1] - a[1] * x[0]]
        sn = math.sqrt(cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2)
        c5 = (ax - ab * ab) / (1.0 - ab * ab)
        if sn < self.wrist_eps:
            # exact wrist singularity: Q = Rot(a, q4+q6); minimum-norm continuous split
            e = self.e_perp
            S = wrap_near(self.sp1(a, e, mv(Q, e)), a0 + g0)
            dlt = S - a0 - g0
            al, ga = a0 + 0.5 * dlt, g0 + 0.5 * dlt
            if al > hi[3]:
                ga += al - hi[3]; al = hi[3]
            elif al < lo[3]:
                ga += al - lo[3]; al = lo[3]
            if ga > hi[5]:
                al += ga - hi[5]; ga = hi[5]
            elif ga < lo[5]:
                al += ga - lo[5]; ga = lo[5]
            w = [clampf(al, lo[3], hi[3]), 0.0, clampf(ga, lo[5], hi[5])]
            return w, (abs(w[0] + w[2] - S) > 1e-9)
        th = math.atan2(sn, c5)
        QTa = mv(mT(Q), a)
        cands = []
        for be in (th, -th):
            R5 = rod(b, be)
            q4 = wrap_near(self.sp1(a, mv(R5, a), x), a0)
            q6 = wrap_near(self.sp1(a, QTa, mv(mT(R5), a)), g0)
            cands.append([q4, be, q6])
        if self.force_flip and abs(qc[4]) > 1e-12:
            # through-pole branch: q5 on the OTHER side of 0 than the seed
            cands = [w for w in cands if w[1] * qc[4] <= 0.0] or cands
        inside = [w for w in cands if lo[3] - 1e-9 <= w[0] <= hi[3] + 1e-9 and lo[4] - 1e-9 <= w[1] <= hi[4] + 1e-9
                  and lo[5] - 1e-9 <= w[2] <= hi[5] + 1e-9]
        if inside:
            w = min(inside, key=lambda w: (w[0] - qc[3]) ** 2 + (w[1] - qc[4]) ** 2 + (w[2] - qc[5]) ** 2)
            return [clampf(w[0], lo[3], hi[3]), clampf(w[1], lo[4], hi[4]), clampf(w[2], lo[5], hi[5])], False
        # no branch inside the limits: remember the plain clipped nearest branch (an
        # 'oblique' projection: the violating joint simply stops) for the caller
        wn = min(cands, key=lambda w: (w[0] - qc[3]) ** 2 + (w[1] - qc[4]) ** 2 + (w[2] - qc[5]) ** 2)
        self.w_clip = [clampf(wn[0], lo[3], hi[3]), clampf(wn[1], lo[4], hi[4]), clampf(wn[2], lo[5], hi[5])]
        Qp = mmul(mmul(self.B, Q), mT(self.B))
        best, bc = None, 1e18
        for w in cands:
            wp = self._project(Qp, w)
            err = rlog(mmul(mT(self._zyz(wp)), Qp))
            cost = math.sqrt(err[0] ** 2 + err[1] ** 2 + err[2] ** 2) \
                + 1e-3 * ((wp[0] - qc[3]) ** 2 + (wp[1] - qc[4]) ** 2 + (wp[2] - qc[5]) ** 2)
            if cost < bc:
                best, bc = wp, cost
        return best, True

    @staticmethod
    def _zyz(w):
        return mmul(mmul(Rz(w[0]), Ry(w[1])), Rz(w[2]))

    def _project(self, Qp, w):
        """Clamp the violating wrist angle(s), refit the others in closed form (ZYZ chart)."""
        lo, hi = self.lo, self.hi
        al, be, ga = w
        for _ in range(2):
            if al < lo[3] or al > hi[3]:
                al = clampf(al, lo[3], hi[3])
                Mx = mmul(Rz(-al), Qp)                        # = Ry(be) Rz(ga)
                be = clampf(math.atan2(Mx[2], Mx[8]), lo[4], hi[4])
                N = mmul(Ry(-be), Mx)                         # = Rz(ga)
                ga = wrap_near(math.atan2(N[3], N[0]), ga)
            if ga < lo[5] or ga > hi[5]:
                ga = clampf(ga, lo[5], hi[5])
                Mx = mmul(Qp, Rz(-ga))                        # = Rz(al) Ry(be)
                be = clampf(math.atan2(-Mx[6], Mx[8]), lo[4], hi[4])
                N = mmul(Mx, Ry(-be))                         # = Rz(al)
                al = wrap_near(math.atan2(N[3], N[0]), al)
            if lo[3] <= al <= hi[3] and lo[5] <= ga <= hi[5]:
                break
        return [clampf(al, lo[3], hi[3]), clampf(be, lo[4], hi[4]), clampf(ga, lo[5], hi[5])]

    # ------------------------------------------------------------ full solve
    def _solve1(self, R, p, qc, pick):
        q4, q6 = qc[3], qc[5]
        self.w_clip = None
        for _ in range(2):
            w6 = mv(R, mv(rod(self.ax6, -q6), self.w6))
            wc = [p[0] + w6[0], p[1] + w6[1], p[2] + w6[2]]
            qa, c1 = self.position(wc, qc, q4, pick)
            qw, c2 = self.wrist(self.wrist_Q(qa, R), qc)
            if abs(qw[0] - q4) < 1e-7 and abs(qw[2] - q6) < 1e-7:
                break
            q4, q6 = qw[0], qw[2]
        q_clip = (qa + self.w_clip) if (c2 and self.w_clip is not None) else None
        return qa + qw, (c1 or c2), q_clip

    def solve(self, R, p, qc):
        """IK of pose (R flat-9, p 3) continuous with qc. Returns (q list, clamped).
        self.q_clip holds the plain-clipped alternative when the wrist was projected."""
        q, cl, qcl = self._solve1(R, p, qc, None)
        if self.shoulder_alt is not None:
            # ambiguous J1 branch (wrist centre ~on the J1 axis): prefer the branch whose
            # wrist can compensate inside its limits, then the smaller joint motion
            q2, cl2, qcl2 = self._solve1(R, p, qc, self.shoulder_alt)
            d1 = sum((a - b) ** 2 for a, b in zip(q, qc))
            d2 = sum((a - b) ** 2 for a, b in zip(q2, qc))
            if (cl and not cl2) or (cl == cl2 and d2 < d1):
                q, cl, qcl = q2, cl2, qcl2
        self.q_clip = qcl
        return q, cl


# -------------------------------------------------------------------------- servo
class AnalyticServo:
    def __init__(self, kin, dt,
                 # lead / anti-windup
                 tau=0.3, orth_leash=0.0,
                 # smoothness: accel limit, braking toward the IK goal, braking at joint limits
                 amax=25.0, abrake=25.0, alim=20.0, vmax_frac=1.0,
                 # direction gates for PROJECTED (limit / reach) steps
                 cos_full=0.6, cos_zero=0.4, ex_full=0.15, ex_zero=0.45,
                 lin_cos0=0.5, lin_cos1=0.7, ang_cos0=0.5, ang_cos1=0.7, off_w=0.5, ls_mu=0.01,
                 # line search / singular reconfiguration
                 n_search=6, starve=0.3, reconf_eps=2e-3, reconf_off=0.25,
                 # IK
                 reach_margin=0.004, L=0.25,
                 # singularity cut-through (damped LS) fallback
                 cut=True, cut_mu=0.03, cut_ratio=0.5, cut_min=0.3, cut_lead=1.5,
                 flip=True, flip_q5=0.1, flip_q3=0.15, flip_off=0.35, flip_ratio=1.5):
        self.kin, self.dt = kin, dt
        self.fk = FastKin(kin)
        self.ik = SphericalIK(self.fk, reach_margin=reach_margin)
        self.lo = np.array(self.fk.lower)
        self.hi = np.array(self.fk.upper)
        self.vmax = np.asarray(kin.vmax, float) * vmax_frac
        self.W = np.array([1, 1, 1, L, L, L], float)
        self.tau, self.orth_leash = tau, orth_leash
        self.amax, self.abrake = amax, abrake
        self.cos_full, self.cos_zero = cos_full, cos_zero
        self.ex_full, self.ex_zero = ex_full, ex_zero
        self.lin_cos0, self.lin_cos1, self.ang_cos0, self.ang_cos1 = lin_cos0, lin_cos1, ang_cos0, ang_cos1
        self.off_w, self.ls_mu = off_w, ls_mu
        self.alim = alim
        self._last_clamped = False
        self.n_search = n_search
        self.reconf_eps, self.reconf_off, self.starve = reconf_eps, reconf_off, starve
        self.flip, self.flip_q5, self.flip_q3, self.flip_off, self.flip_ratio = flip, flip_q5, flip_q3, flip_off, flip_ratio
        self.cut, self.cut_mu, self.cut_ratio, self.cut_min, self.cut_lead = cut, cut_mu, cut_ratio, cut_min, cut_lead
        self.reset(np.zeros(6))

    def reset(self, q0):
        q0 = np.clip(np.asarray(q0, float), self.lo, self.hi)
        self.qd = np.zeros(6)
        R, p = self.fk.fk(q0.tolist())
        self.Rt, self.pt = R, p
        self.stats = dict(ticks=0, search=0, reconf=0, clamp=0)

    # ------------------------------------------------------------ lead / anti-windup
    def _lead(self, R, p, twist):
        dt = self.dt
        cw = self.W * twist
        nc = float(np.sqrt(cw @ cw))
        if nc < 1e-9:
            self.Rt, self.pt = R, p
            return np.zeros(6), cw, 0.0
        pt = [self.pt[i] + twist[i] * dt for i in range(3)]
        Rt = mmul(rexp([twist[3] * dt, twist[4] * dt, twist[5] * dt]), self.Rt)
        lr = rlog(mmul(Rt, mT(R)))
        lw = self.W * np.array([pt[0] - p[0], pt[1] - p[1], pt[2] - p[2], lr[0], lr[1], lr[2]])
        ch = cw / nc
        al = float(lw @ ch)
        orth = lw - al * ch
        al = min(max(al, 0.0), self.tau * nc + nc * dt)
        no = float(np.sqrt(orth @ orth))
        if no > self.orth_leash:
            orth = orth * (self.orth_leash / no)
        lw = al * ch + orth
        l = lw / self.W
        self.pt = [p[0] + l[0], p[1] + l[1], p[2] + l[2]]
        self.Rt = mmul(rexp(l[3:].tolist()), R)
        return lw, cw, nc

    def _motion(self, R0, p0, q):
        R, p = self.fk.fk(q)
        r = rlog(mmul(R, mT(R0)))
        return self.W * np.array([p[0] - p0[0], p[1] - p0[1], p[2] - p0[2], r[0], r[1], r[2]])

    def _gain(self, m, ch, req):
        """Acceptance gain in [0,1] for a PROJECTED (clamped) IK step: predicted weighted motion
        m vs requested weighted motion req (= f * lead), both split into a linear and an
        angular channel.
        * Channel-wise Thales test: dropping (part of) a channel, or sliding along a boundary
          inside a channel, keeps each channel's motion inside the ball with diameter
          [0, req_ch]; motion OUTSIDE it (e.g. a rotation the operator did not ask for, or a
          translation produced by a J4 'substitute' for a blocked J6 roll) is added motion.
          excess e = |(dist of m_ch outside its ball)| / |m|:  e <= ex_full -> 1, >= ex_zero -> 0.
        * Global direction: cos(m, c) <= cos_zero -> 0, >= cos_full -> 1."""
        mm = float(m @ m)
        if mm < 1e-20:
            return 0.0
        nm = math.sqrt(mm)
        cs = float(m @ ch) / nm
        g = clampf((cs - self.cos_zero) / (self.cos_full - self.cos_zero), 0.0, 1.0)
        if g <= 0.0:
            return 0.0
        e2 = 0.0
        for a, b, c0, c1 in ((0, 3, self.lin_cos0, self.lin_cos1), (3, 6, self.ang_cos0, self.ang_cos1)):
            mc, rc = m[a:b], 0.5 * req[a:b]
            dvec = mc - rc
            nr = math.sqrt(float(rc @ rc))
            ex = math.sqrt(float(dvec @ dvec)) - nr
            if ex > 0.0:
                e2 += ex * ex
            # per-channel direction: a rotation must be about (nearly) the commanded axis,
            # a translation (more leniently: boundary sliding) along the commanded direction
            nmc = math.sqrt(float(mc @ mc))
            if nr > 1e-12 and nmc > 0.05 * nm:
                cc = float(mc @ rc) / (nmc * nr)
                g = min(g, clampf((cc - c0) / (c1 - c0), 0.0, 1.0))
        ex = math.sqrt(e2) / nm
        g2 = clampf((self.ex_zero - ex) / (self.ex_zero - self.ex_full), 0.0, 1.0)
        return min(g, g2)

    def _eval(self, R, p, q, lw, ch, f, vlim, full=True):
        """IK of Target(f). Returns (step, ratio(max |step|/vlim), gain, progress)."""
        l = (f * lw / self.W).tolist()
        Rt = mmul(rexp(l[3:]), R)
        pt = [p[0] + l[0], p[1] + l[1], p[2] + l[2]]
        qs, clamped = self.ik.solve(Rt, pt, q.tolist())
        if clamped:
            # Projected target. Candidates: (a) closed-form refit (geodesically nearest pose),
            # (b) plain clipping of the nearest branch (the limited joint just stops),
            # (c) bounded weighted least-squares step toward f*lead (orthogonal projection
            # of the request onto the feasible joint box, linearised). Each is checked by FK
            # and gated by direction (_gain); keep the best  along - off_w * off.
            cands = [qs]
            if full:
                if self.ik.q_clip is not None:
                    cands.append(self.ik.q_clip)
                cands.append((q + self._box_ls(q, f * lw)).tolist())
            best = None
            req = f * lw
            for qc_ in cands:
                m = self._motion(R, p, qc_)
                g = self._gain(m, ch, req)
                al = float(m @ ch)
                off = math.sqrt(max(float(m @ m) - al * al, 0.0))
                sc = g * (al - self.off_w * off)
                if best is None or sc > best[3]:
                    best = (qc_, g, g * max(al, 0.0), sc)
            qs, g, prog, _ = best
            if best[3] <= 0.0:
                g, prog = 0.0, 0.0
            d = np.array(qs) - q
            ratio = float(np.max(np.abs(d) / vlim))
        else:
            d = np.array(qs) - q
            ratio = float(np.max(np.abs(d) / vlim))
            g, prog = 1.0, f * float(lw @ ch)
        self._last_clamped = clamped
        return d, ratio, g, prog

    def _box_ls(self, q, xw, mu=None):
        """min |W J dq - xw|^2 + mu^2 |dq|^2  s.t. q+dq inside the joint box (active set)."""
        _, _, J = self.fk.fk_jac(q.tolist())
        Jw = J * self.W[:, None]
        lo = self.lo - q
        hi = self.hi - q
        free = np.ones(6, bool)
        dq = np.zeros(6)
        mu2 = (self.ls_mu if mu is None else mu) ** 2
        for _ in range(4):
            r = xw - Jw[:, ~free] @ dq[~free]
            Jf = Jw[:, free]
            dq[free] = np.linalg.solve(Jf.T @ Jf + mu2 * np.eye(int(free.sum())), Jf.T @ r)
            viol = free & ((dq < lo) | (dq > hi))
            if not viol.any():
                break
            dq = np.clip(dq, lo, hi)
            free &= ~viol
            if not free.any():
                break
        return np.clip(dq, lo, hi)

    def _branch_cross(self, R, p, q, ch, nc, vlim, best_pr):
        """Branch crossing near (not at) a singularity that the exact nearest-branch IK cannot
        pass: J5 ~ 0 (wrist pole: J5 changes sign) or q3 ~ full stretch (elbow side changes).
        The destination is the FULL-horizon lead (tau of stick ahead), solved on the other
        branch; the step is the joint-space chord toward it, scaled to vmax. Committed when that
        branch is at least as close as the nearest-branch solution of the same target (or the
        latter is projected) and the chord's off-motion is <= flip_ratio * along; otherwise only
        taken if it beats best_pr with small off. Returns (step, goal) or None."""
        dt = self.dt
        kinds = []
        if abs(q[4]) < self.flip_q5:
            kinds.append('wrist')
        if abs(q[2] - self.ik.phi) < self.flip_q3:
            kinds.append('elbow')
        if not kinds:
            return None
        l1 = (ch * (self.tau * nc + nc * dt) / self.W).tolist()
        Rh, ph = mmul(rexp(l1[3:]), R), [p[0] + l1[0], p[1] + l1[1], p[2] + l1[2]]
        qn_h, cln_h = self.ik.solve(Rh, ph, q.tolist())
        dn = float(np.max(np.abs(np.array(qn_h) - q)))
        out, out_sc = None, -1e18
        for kd in kinds:
            if kd == 'wrist':
                if abs(q[4]) < 1e-12:
                    continue
                self.ik.force_flip = True
            else:
                self.ik.force_elbow = True
            try:
                qf, clf = self.ik.solve(Rh, ph, q.tolist())
            finally:
                self.ik.force_flip = self.ik.force_elbow = False
            if clf:
                continue
            df = np.array(qf) - q
            dfs = df / max(float(np.max(np.abs(df) / vlim)), 1.0)
            m = self._motion(R, p, (q + dfs).tolist())
            al = float(m @ ch)
            off = math.sqrt(max(float(m @ m) - al * al, 0.0))
            near = cln_h or float(np.max(np.abs(df))) <= dn + 1e-9
            ok = al > 0.0 and ((near and off <= self.flip_ratio * al)
                               or (al > best_pr and off <= self.flip_off * nc * dt))
            sc = al - self.off_w * off + (1.0 if near else 0.0)
            if ok and sc > out_sc:
                out, out_sc = (dfs, df), sc
                self.stats[kd + '_flip'] = self.stats.get(kd + '_flip', 0) + 1
        return out

    # ------------------------------------------------------------ step
    def step(self, q, twist):
        q = np.clip(np.asarray(q, float), self.lo, self.hi)
        twist = np.asarray(twist, float)
        dt = self.dt
        self.stats['ticks'] += 1
        R, p = self.fk.fk(q.tolist())
        lw, cw, nc = self._lead(R, p, twist)
        step = np.zeros(6)
        if nc > 1e-9:
            ch = cw / nc
            vlim = self.vmax * dt
            d, r, g, pr = self._eval(R, p, q, lw, ch, 1.0, vlim)
            goal = d
            if r <= 1.0:
                best_pr, best, best_cl = pr, g * d, self._last_clamped
            elif self._last_clamped:
                # projected step (limits / reach shell): already small and ~linear in f,
                # so a uniform velocity scaling replaces the line search
                best_pr, best, best_cl = pr / r, g * d / r, True
            else:
                self.stats['search'] += 1
                best_pr, best, best_cl = 0.0, np.zeros(6), False
                f_ok, f_bad = 0.0, 1.0
                f = 0.98 / r
                for _ in range(self.n_search):
                    d, r, g, pr = self._eval(R, p, q, lw, ch, f, vlim, full=False)
                    if r <= 1.0:
                        if pr >= best_pr:
                            best_pr, best, best_cl = pr, g * d, self._last_clamped
                        f_ok = max(f_ok, f)
                        if r > 0.9:
                            break
                        fn = f * 0.98 / max(r, 1e-6)
                        f = min(fn, 0.5 * (f + f_bad)) if fn >= f_bad else fn
                    else:
                        f_bad = min(f_bad, f)
                        fn = f * 0.98 / r
                        f = max(fn, 0.5 * (f_ok + f)) if f_ok > 0 and fn <= f_ok else fn
                        if f < 1e-4:
                            break
                if best_pr < self.starve * nc * dt:
                    best_sc = -1e9
                    nl = float(np.sqrt(lw @ lw))
                    fr = min(1.0, self.reconf_eps / max(nl, 1e-12))
                    l = (fr * lw / self.W).tolist()
                    Rr = mmul(rexp(l[3:]), R)
                    pr_ = [p[0] + l[0], p[1] + l[1], p[2] + l[2]]
                    qs, _ = self.ik.solve(Rr, pr_, q.tolist())
                    dr = np.array(qs) - q
                    goal_r = dr
                    s = float(np.max(np.abs(dr) / vlim))
                    cands = [dr / max(s, 1.0)]          # (a) joint-space chord toward the IK jump
                    if s > 1.0:
                        # (b) partial reconfiguration: the joint with the largest jump ('lead')
                        # moves at full speed toward its IK value; the other joints are
                        # re-solved by 2 locked-lead Gauss-Newton steps that HOLD the current
                        # pose, so the path follows the (near-)null-motion manifold instead
                        # of the chord (exact null motion at J5 = 0 or with the wrist centre
                        # on the J1 axis).
                        k = int(np.argmax(np.abs(dr) / vlim))
                        qm = q + dr / s
                        for _ in range(2):
                            Rc, pc, J = self.fk.fk_jac(qm.tolist())
                            er = rlog(mmul(R, mT(Rc)))
                            e = self.W * np.array([p[0] - pc[0], p[1] - pc[1], p[2] - pc[2], er[0], er[1], er[2]])
                            Jw = J * self.W[:, None]
                            Jw[:, k] = 0.0
                            dq = np.linalg.solve(Jw.T @ Jw + 1e-6 * np.eye(6), Jw.T @ e)
                            qm = np.clip(qm + dq, self.lo, self.hi)
                        d2 = qm - q
                        s2 = float(np.max(np.abs(d2) / vlim))
                        cands.append(d2 / max(s2, 1.0))
                    n_ik = len(cands)
                    if self.cut:
                        # (c) singularity CUT-THROUGH: near (not at) a wrist/shoulder/elbow
                        # singularity the exact continuous IK needs a ~pi joint swing, so the
                        # line search starves and (a)/(b) chase a jumping IK goal. A damped LS
                        # step toward a short piece of the lead passes the singularity with a
                        # small transient pose error; once across, the exact IK (nearest branch)
                        # is continuous again.
                        nl = float(np.sqrt(lw @ lw))
                        xw = lw * min(1.0, self.cut_lead * nc * dt / max(nl, 1e-12))
                        dc = self._box_ls(q, xw, self.cut_mu)
                        sc_ = float(np.max(np.abs(dc) / vlim))
                        cands.append(dc / max(sc_, 1.0))
                    for ci, dr in enumerate(cands):
                        m = self._motion(R, p, (q + dr).tolist())
                        if ci >= n_ik:
                            al = float(m @ ch)
                            off = math.sqrt(max(float(m @ m) - al * al, 0.0))
                            sc = al - self.off_w * off
                            if al >= self.cut_min * nc * dt and off <= self.cut_ratio * al and sc > best_sc:
                                best, best_sc = dr, sc
                                best_cl = False
                                goal = 100.0 * dr          # no goal braking for the cut step (accel limit still applies)
                                self.stats['cut'] = self.stats.get('cut', 0) + 1
                            continue
                        al = float(m @ ch)
                        off = math.sqrt(max(float(m @ m) - al * al, 0.0))
                        sc = al - self.off_w * off
                        if off <= self.reconf_off * nc * dt and al >= best_pr - 1e-12 - 0.1 * nc * dt \
                                and sc > best_sc:
                            best, best_sc = dr, sc
                            best_cl = False
                            goal = goal_r
                            self.stats['reconf'] += 1
            if self.flip and best_pr < self.starve * nc * dt:
                fb = self._branch_cross(R, p, q, ch, nc, vlim, best_pr)
                if fb is not None:
                    best, goal = fb
                    best_cl = False
            step = best
            # braking-aware uniform velocity shaping: |v_i| <= sqrt(2 a_b |goal_i|), where
            # goal = joint distance to the IK solution of the full (leashed) target
            a = np.abs(step)
            mx = a > 1e-12
            if np.any(mx):
                sb = float(np.min(np.sqrt(2.0 * self.abrake * np.abs(goal[mx])) * dt / a[mx]))
                if sb < 1.0:
                    step = step * sb
        v = step / dt
        # joint-limit braking (uniform, keeps direction): a joint heading for its limit
        # may not be faster than sqrt(2 a_lim dist) -> it arrives with ~zero speed
        dist = np.where(v > 0, self.hi - q, self.lo - q)
        mv_ = np.abs(v) > 1e-9
        if np.any(mv_):
            h = 0.5 * self.alim * dt
            vb = np.sqrt(h * h + 2.0 * self.alim * np.abs(dist[mv_])) - h   # discrete-time stopping speed
            sl = float(np.min(vb / np.abs(v[mv_])))
            if sl < 1.0:
                v = v * sl
        dv = v - self.qd
        s = float(np.max(np.abs(dv))) / (self.amax * dt)
        if s > 1.0:
            v = self.qd + dv / s
        sv = float(np.max(np.abs(v) / self.vmax))
        if sv > 1.0:
            v = v / sv
        # per-joint safety brake (only binds if the uniform accel limit kept a joint too fast)
        h = 0.5 * self.alim * dt
        dist = np.where(v > 0, self.hi - q, q - self.lo)
        vstop = np.sqrt(h * h + 2.0 * self.alim * np.maximum(dist, 0.0)) - h
        v = np.clip(v, -vstop, vstop)
        qn = np.clip(q + v * dt, self.lo, self.hi)
        self.qd = (qn - q) / dt
        if nc > 1e-9 and best_cl:
            # anti-windup: the target was projected (limit / reach shell) -> no lead is kept
            # in the infeasible direction
            self.Rt, self.pt = self.fk.fk(qn.tolist())
        return qn


def make_solver(kin, dt, **params):
    return AnalyticServo(kin, dt, **params)
