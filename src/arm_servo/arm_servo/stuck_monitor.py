"""Detect "stick deflected but the arm isn't moving" and explain why.

Each servo tick compares the motion actually commanded to the joints (FK of
the old vs new joint command) with the stick command. When progress along the
command stays below ``progress_threshold`` for ``hold_time`` seconds, it
diagnoses once per episode, using a first-order feasibility check
(bounded least squares over a short horizon):

* lost direction:  even ignoring position limits, the Jacobian cannot produce
                   the command -> singularity (wrist straight, arm
                   stretched/folded, or wrist over the J1 axis).
* joint limit:     possible without position limits but not with them ->
                   names the joints the free solution would push past a limit.
* solver trap:     a feasible motion exists but the solver isn't taking it ->
                   worth reporting (the message includes q).
"""

import numpy as np
from scipy.optimize import lsq_linear

from arm_servo.kinematics import rot_log

L = 0.25                       # m: angular rows are scaled by this so rad and m compare
W = np.diag([1, 1, 1, L, L, L])
AXIS_WORDS = ['x', 'y', 'z', 'roll', 'pitch', 'yaw']


def describe_command(cmd_world):
    """[v; w] in the command frame -> e.g. '+x -z +yaw'."""
    scale = np.array([0.15] * 3 + [0.5] * 3)
    parts = [f'{"+" if c > 0 else "-"}{AXIS_WORDS[i]}' for i, c in enumerate(cmd_world)
             if abs(c) > 0.1 * scale[i]]
    return ' '.join(parts) or '(none)'


class StuckMonitor:
    def __init__(self, kin, dt, progress_threshold=0.2, hold_time=0.4, limit_eps=0.02):
        self.kin, self.dt = kin, dt
        self.thr, self.hold, self.eps = progress_threshold, hold_time, limit_eps
        self.t_stuck = 0.0
        self.reported = False
        self.last_reason = ''

    def reset(self):
        self.t_stuck = 0.0
        self.reported = False
        self.last_reason = ''

    def update(self, q_old, q_new, twist_base):
        """Returns a diagnosis string the first tick an episode is confirmed, else None."""
        c = W @ twist_base
        nc = np.linalg.norm(c)
        if nc < 0.3 * 0.15:            # ramping up / tiny command: don't judge
            return None
        Ta, Tb = self.kin.fk(q_old), self.kin.fk(q_new)
        xa =np.concatenate([(Tb[:3, 3] - Ta[:3, 3]), rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / self.dt
        progress = float((W @ xa) @ c) / nc ** 2
        if progress >= self.thr:
            self.reset()
            return None
        self.t_stuck += self.dt
        if self.t_stuck < self.hold or self.reported:
            return None
        self.reported = True
        self.last_reason = self.diagnose(q_new, twist_base)
        return self.last_reason

    def first_order(self, q, twist_base, h=0.1, limits=True):
        """Best motion over horizon h (bounded least squares) -> (progress, off, dq).
        progress = fraction of the command achieved along it, off = unwanted motion / command."""
        J = W @ self.kin.jacobian(q)
        c = W @ twist_base * h
        lo, hi = -self.kin.vmax * h, self.kin.vmax * h
        if limits:
            lo = np.maximum(lo, self.kin.lower - q)
            hi = np.minimum(hi, self.kin.upper - q)
        hi = np.maximum(hi, lo + 1e-12)
        dq = lsq_linear(J, c, bounds=(lo, hi)).x
        x = J @ dq
        p = float(x @ c) / float(c @ c)
        return p, float(np.linalg.norm(x - p * c) / np.linalg.norm(c)), dq

    @staticmethod
    def _clean(p, off):
        return p >= 0.5 and off <= 0.25

    def diagnose(self, q, twist_base):
        names = self.kin.joint_names
        p_lim, off_lim, _ = self.first_order(q, twist_base, limits=True)
        p_free, off_free, dq_free = self.first_order(q, twist_base, limits=False)
        if self._clean(p_lim, off_lim):
            return (f'solver trap - a clean motion ({p_lim:.0%} of the command) exists but the solver is not '
                    f'taking it (please report: q={np.round(q, 3).tolist()})')
        at = [i for i in range(self.kin.n)
              if q[i] > self.kin.upper[i] - self.eps or q[i] < self.kin.lower[i] + self.eps]
        if self._clean(p_free, off_free):
            pushed = [i for i in range(self.kin.n)
                      if (dq_free[i] > 1e-6 and q[i] + dq_free[i] > self.kin.upper[i] - self.eps)
                      or (dq_free[i] < -1e-6 and q[i] + dq_free[i] < self.kin.lower[i] + self.eps)]
            joints = pushed or at
            txt = ', '.join(f'{names[i]} at {"upper" if q[i] > 0.5 * (self.kin.lower[i] + self.kin.upper[i]) else "lower"} '
                            f'limit ({np.degrees(q[i]):+.0f} deg)' for i in joints) or 'a joint limit'
            return f'blocked by joint limit - {txt}'
        if abs(q[4]) < 0.1:
            why = ('wrist straight (Joint5 ~ 0): this rotation is unavailable until the wrist bends '
                   '(try a little pitch first)')
        else:
            why = ('arm at a singularity (fully stretched / folded, or wrist centre over the Joint1 axis): '
                   'this direction is momentarily unavailable; move another way first')
        extra = (' [also at limit: ' + ', '.join(names[i] for i in at) + ']') if at else ''
        return f'lost direction - {why}{extra}'
