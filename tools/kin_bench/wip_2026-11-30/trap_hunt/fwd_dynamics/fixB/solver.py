"""Forward-dynamics (FZI cartesian_controllers style) Cartesian servo for dicerox.

No Jacobian inversion. The arm is a virtual mechanical system driven by a
Cartesian spring-damper attached to a leashed target pose (weighted twist space,
angular rows x L = 0.25 m):

  target  <- target (+) twist*dt                       (stick integrates into a pose)
  e       = W * pose_error(target, fk(q))              (leashed to |e| <= leash)
  F       = K(c) e + D(c) (W twist - Jw qd)             (spring + damper with velocity feed-forward)
  tau     = Jw^T F + tau_lim + tau_wrist
  M_v qdd = tau - Dq qd - alpha M_v qd                  (M_v = mscale*M_link(q) + armature)

integrated with ONE linearly-implicit (backward) Euler step per 10 ms tick:

  (M_v (1/h + alpha) + Dq + Jw^T D Jw + h Jw^T K Jw) qd+ = M_v qd/h + Jw^T (K e + D W twist) + tau_lim + tau_wrist

The system matrix is SPD (M_v > 0) for every q, so it is always solvable; the
Jacobian is never inverted. Joint stops enter as unilateral constraints (active
set on a discrete braking envelope), then acceleration / velocity clamps by
uniform (direction-preserving) scaling.

Additions on top of textbook FD (each can be switched off, see the ablations in NOTES.md):
  * direction-preserving stiffness: K = k_par c c^T + k_perp (I - c c^T), c = unit
    weighted command. k_perp > k_par means "move along the stick rather than sideways".
  * tau_perp: the sideways part of the stored error is forgotten (correcting past
    sideways deviation would itself be sideways motion).
  * wrist re-orientation potential: near J5 = 0 a joint-space spring on the J4/J6
    counter-rotation (exact null motion at J5 = 0) turns a5 onto the part of the
    orientation demand the straight wrist cannot produce. J^T F is exactly zero
    along the lost direction, so pure FD never starts this reconfiguration.
  * Rayleigh momentum damping alpha*M_v: stops momentum carrying the arm back and
    forth across the stretched-elbow singularity (boundary chatter).
  * release: with the stick released the target snaps onto the arm (tau_rel) and the
    limit potential is switched off, so nothing is executed as drift.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastkin import FastKin  # noqa: E402

URDF = os.environ.get('ARM_URDF', '/home/arepo/s32/src/arm_description/urdf/dicerox_full.urdf')


def rot_log(R):
    c = min(1.0, max(-1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5))
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    if math.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        return A[:, k] / math.sqrt(max(A[k, k], 1e-12)) * th
    return th / (2.0 * math.sin(th)) * v


def rot_exp(w):
    th = math.sqrt(float(w @ w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


class FwdDynServo:
    def __init__(self, kin, dt, L=0.25,
                 # Cartesian spring/damper (weighted space; units N/m-ish on a unit virtual system)
                 k_par=3000.0, k_perp=10000.0, k_hold=10000.0,
                 d_par=60.0, d_perp=120.0, d_hold=200.0,
                 # virtual inertia: mscale * M_link(q) + diag(armature)
                 mscale=0.3, armature=0.004, dq=0.02,
                 # target leash (weighted norm) and release decay
                 leash=0.008, tau_rel=0.005,
                 # clamps
                 amax=15.0, brake_a=10.0,
                 # joint-limit repulsion
                 lim_band=0.15, lim_k=2.0, active_set=True,
                 # wrist re-orientation potential
                 w_k=1.0, w_d=0.08, w_q5=0.25, w_e0=0.1, w_err=1.0, w_margin=0.05, w_sat=1.0,
                 alpha=20.0, tau_perp=0.1, m_const=None,
                 # TRAPFIX: whole-arm gate of the wrist potential + motion-consistent branch choice
                 w_gate_l0=0.3, w_gate_lw=0.3, w_gate_lam=0.02, w_vbranch=0.5,
                 # TRAPFIX B: direction-fidelity governor (0 = off)
                 fid_ratio=0.5, fid_floor=0.1,
                 **_):
        self.kin, self.h = kin, dt
        try:
            self.fk = FastKin(kin, URDF)
        except Exception:  # noqa: BLE001  (no <inertial> data -> constant diagonal virtual inertia)
            self.fk = FastKin(kin, None)
            m_const = 0.03 if m_const is None else m_const
        self.m_const = None if m_const is None else (np.full(6, m_const) if np.isscalar(m_const)
                                                      else np.asarray(m_const, float))
        self.w = np.array([1, 1, 1, L, L, L], float)
        self.winv = 1.0 / self.w
        self.k_par, self.k_perp, self.k_hold = k_par, k_perp, k_hold
        self.d_par, self.d_perp, self.d_hold = d_par, d_perp, d_hold
        self.mscale = mscale
        self.arm = np.full(6, armature) if np.isscalar(armature) else np.asarray(armature, float)
        self.dq = dq
        self.leash, self.tau_rel = leash, tau_rel
        self.amax, self.brake_a = amax, brake_a
        self.lim_band, self.lim_k, self.active_set = lim_band, lim_k, active_set
        self.w_k, self.w_d, self.w_q5, self.w_e0 = w_k, w_d, w_q5, w_e0
        self.w_margin, self.w_sat, self.w_err = w_margin, w_sat, w_err
        self.alpha = alpha
        self.tau_perp = tau_perp
        self.w_gate_l0, self.w_gate_lw, self.w_gate_lam = w_gate_l0, w_gate_lw, w_gate_lam
        self.w_vbranch = w_vbranch
        self.fid_ratio, self.fid_floor = fid_ratio, fid_floor
        self.lo, self.hi, self.vmax = kin.lower.copy(), kin.upper.copy(), kin.vmax.copy()
        self.I6 = np.eye(6)
        self.dbg = ''

    def reset(self, q0):
        q0 = np.asarray(q0, float)
        R, p, _, _ = self.fk.fk_jac(q0)
        self.pt, self.Rt = p.copy(), R.copy()
        self.qd = np.zeros(6)
        self._wsg = 1

    # ------------------------------------------------------------------ helpers
    def _limit_torque(self, q):
        tau = np.zeros(6)
        b = self.lim_band
        dlo = q - self.lo
        dhi = self.hi - q
        m = dlo < b
        tau[m] += self.lim_k * ((b - dlo[m]) / b) ** 2
        m = dhi < b
        tau[m] -= self.lim_k * ((b - dhi[m]) / b) ** 2
        return tau

    def _arm_lost(self, Jw, cw):
        """Fraction of the (weighted) command the WHOLE arm cannot produce at first order (DLS filter)."""
        nc = math.sqrt(float(cw @ cw))
        if nc < 1e-6:
            return 1.0
        U, s, _ = np.linalg.svd(Jw)
        a = U.T @ (cw / nc)
        f = s * s / (s * s + self.w_gate_lam ** 2)
        return max(0.0, 1.0 - float(np.sum(f * a * a)))

    def _wrist_torque(self, q, qd, z, e_rot, Jw=None, cw=None):
        """J4/J6 counter-rotation spring turning a5 onto the unreachable orientation demand."""
        if self.w_k <= 0.0:
            return None
        act_q = math.exp(-(q[4] / self.w_q5) ** 2)
        if act_q < 1e-3:
            return None
        # TRAPFIX 1: the wrist-only test (a5 not on the demand) fires even when the arm joints can
        # produce the command (p1 0.77-0.99 in the trapped cases). Gate by the whole-arm shortfall.
        if Jw is not None and cw is not None and self.w_gate_lw > 0.0:
            g = (self._arm_lost(Jw, cw) - self.w_gate_l0) / self.w_gate_lw
            act_q *= min(1.0, max(0.0, g))
            if act_q < 1e-3:
                return None
        z4, z5, z6 = z[3], z[4], z[5]
        ep = e_rot - (e_rot @ z4) * z4            # demand the J4 axis cannot provide
        n_ep = math.sqrt(float(ep @ ep))
        if n_ep < 1e-9:
            return None
        eh = ep / n_ep
        phi = math.atan2(float(z4 @ np.cross(z5, eh)), float(z5 @ eh))   # J4 turn that puts a5 on eh
        s46 = float(z4 @ z6)                       # J6 counter-rotation sign for null motion
        lo4, hi4 = self.lo[3] + self.w_margin, self.hi[3] - self.w_margin
        lo6, hi6 = self.lo[5] + self.w_margin, self.hi[5] - self.w_margin
        # admissible J4 swing so that both J4 and the counter-rotating J6 stay inside limits
        if s46 >= 0.0:
            dmin, dmax = max(lo4 - q[3], q[5] - hi6), min(hi4 - q[3], q[5] - lo6)
        else:
            dmin, dmax = max(lo4 - q[3], lo6 - q[5]), min(hi4 - q[3], hi6 - q[5])
        best = None
        nv0 = np.zeros(6)
        nv0[3], nv0[5] = 1.0, -s46
        s_null = float(nv0 @ qd) / math.sqrt(2.0)      # current J4/J6 null-coordinate speed (rad/s)
        for sg, d in ((1, phi), (-1, phi - math.copysign(math.pi, phi))):   # a5 on +eh / -eh
            dc = min(max(d, dmin), dmax) if dmin <= dmax else 0.0
            cost = 2.0 * abs(d - dc) + 0.1 * abs(dc) + (0.0 if sg == self._wsg else 0.15)
            # TRAPFIX 2: do not pick the branch that reverses a J4 swing the task is already making
            cost += self.w_vbranch * max(0.0, -math.copysign(1.0, dc) * s_null) if dc != 0.0 else 0.0
            if best is None or cost < best[0]:
                best = (cost, dc, sg)
        _, d, self._wsg = best
        # the useful part of the demand is the one orthogonal to a5 (a5 already covers its own part)
        lost = abs(math.sin(phi))
        act = act_q * min(1.0, n_ep * lost / self.w_e0)
        d = max(-self.w_sat, min(self.w_sat, d))
        nvec = np.zeros(6)
        nvec[3], nvec[5] = 1.0, -s46
        nvec *= 1.0 / math.sqrt(2.0)
        s = float(nvec @ qd)
        tau = (self.w_k * act * d * math.sqrt(2.0) - self.w_d * act * s) * nvec
        self.dbg = f'wr act={act:.2f} d={d:+.2f}'
        return tau

    def _brake_v(self, d):
        """Largest speed from which a discrete-time stop at decel brake_a fits in distance d."""
        ah = self.brake_a * self.h
        return np.minimum(ah * (np.sqrt(0.25 + 2.0 * np.maximum(d, 0.0) / (ah * self.h)) - 0.5),
                          np.maximum(d, 0.0) / self.h)

    def _solve_box(self, A, b, lo, hi):
        fixed = np.zeros(6, bool)
        x = np.linalg.solve(A, b)
        xc = np.zeros(6)
        for _ in range(6):
            viol = (~fixed) & ((x < lo) | (x > hi))
            if not viol.any():
                break
            xc[viol] = np.where(x[viol] < lo[viol], lo[viol], hi[viol])
            fixed |= viol
            fr = ~fixed
            x = xc.copy()
            if fr.any():
                x[fr] = np.linalg.solve(A[np.ix_(fr, fr)], b[fr] - A[np.ix_(fr, fixed)] @ xc[fixed])
        return x

    # --------------------------------------------------------------------- step
    def step(self, q, twist):
        q = np.asarray(q, float).copy()
        twist = np.asarray(twist, float)
        h = self.h
        w = self.w
        self.dbg = ''
        # 1. stick -> target pose
        self.pt = self.pt + twist[:3] * h
        self.Rt = rot_exp(twist[3:] * h) @ self.Rt
        R, p, J, fr = self.fk.fk_jac(q)
        e = np.concatenate([self.pt - p, rot_log(self.Rt @ R.T)])
        ew = w * e
        cw = w * twist
        nc = math.sqrt(float(cw @ cw))
        released = nc < 1e-9
        if released and self.tau_rel > 0.0:
            ew = ew * math.exp(-h / self.tau_rel)
        perp_mod = False
        if not released and self.tau_perp >= 0.0:
            # forget the sideways part of the stored error (it is past deviation, correcting it = off motion)
            c0 = cw / nc
            ep = ew - (c0 @ ew) * c0
            f = math.exp(-h / self.tau_perp) if self.tau_perp > 0.0 else 0.0
            ew = ew - (1.0 - f) * ep
            perp_mod = True
        n = math.sqrt(float(ew @ ew))
        if n > self.leash:
            ew *= self.leash / n
        if released or perp_mod or n > self.leash:
            e = ew * self.winv
            self.pt = p + e[:3]
            self.Rt = rot_exp(e[3:]) @ R
        Jw = w[:, None] * J
        # 2. stiffness / damping (direction preserving)
        JtJ = Jw.T @ Jw
        if nc > 1e-6:
            c = cw / nc
            jc = Jw.T @ c
            KJ = self.k_perp * JtJ + (self.k_par - self.k_perp) * np.outer(jc, jc)
            DJ = self.d_perp * JtJ + (self.d_par - self.d_perp) * np.outer(jc, jc)
            Fe = self.k_perp * ew + (self.k_par - self.k_perp) * (c @ ew) * c
            Fv = self.d_par * cw            # cw is along c
        else:
            KJ = self.k_hold * JtJ
            DJ = self.d_hold * JtJ
            Fe = self.k_hold * ew
            Fv = np.zeros(6)
        if self.m_const is None:
            M = self.mscale * self.fk.inertia(fr) + np.diag(self.arm)
        else:
            M = np.diag(self.m_const)
        qd = self.qd
        tau = Jw.T @ (Fe + Fv)
        if not released:   # a limit potential would fight pose holding -> drift; braking still guards limits
            tau = tau + self._limit_torque(q)
        tw = self._wrist_torque(q, qd, fr[0], twist[3:] + self.w_err * e[3:],
                                Jw=w[:, None] * J, cw=(cw if nc > 1e-6 else None))
        if tw is not None:
            tau = tau + tw
        # 3. linearly implicit Euler: one SPD solve per tick
        A = M * (1.0 / h + self.alpha) + self.dq * self.I6 + DJ + h * KJ
        b = M @ qd / h + tau
        # joint stops as unilateral constraints (active set): a joint whose braking envelope
        # would be exceeded is held on that envelope and the REST of the arm re-solves, so the
        # stop's reaction redistributes motion instead of bending the Cartesian direction.
        vb_hi = self._brake_v(self.hi - q)
        vb_lo = -self._brake_v(q - self.lo)
        qd_new = self._solve_box(A, b, vb_lo, vb_hi) if self.active_set else np.linalg.solve(A, b)
        # clamps: acceleration and velocity by uniform scaling (direction preserving)
        dqd = qd_new - qd
        a = np.max(np.abs(dqd)) / (self.amax * h)
        if a > 1.0:
            qd_new = qd + dqd / a
        s = np.max(np.abs(qd_new) / self.vmax)
        if s > 1.0:
            qd_new = qd_new / s
        qd_new = np.minimum(np.maximum(qd_new, vb_lo), vb_hi)
        if self.fid_ratio > 0.0 and nc > 1e-6:
            # blocked / partly infeasible: the spring keeps finding a sideways compromise and the arm
            # slides. Allow sideways speed only in proportion to the along speed actually achieved.
            v = Jw @ qd_new
            al = float(c @ v)
            of = math.sqrt(max(0.0, float(v @ v) - al * al))
            allow = self.fid_ratio * max(al, 0.0) + self.fid_floor * nc
            if of > allow:
                qd_new = qd_new * (allow / of)
        qn = np.minimum(np.maximum(q + h * qd_new, self.lo), self.hi)
        if not np.all(np.isfinite(qn)):   # cannot happen with SPD A; belt and braces for a motor stream
            self.qd = np.zeros(6)
            return np.minimum(np.maximum(q, self.lo), self.hi)
        self.qd = (qn - q) / h
        return qn


def make_solver(kin, dt, **params):
    return FwdDynServo(kin, dt, **params)
