"""Baseline (c): emulation of MoveIt 2 Servo (Humble) Cartesian servoing.

Reconstructed from moveit_servo (Humble) servo_calcs.cpp / enforce_limits.cpp:

  cartesianServoCalcs():
    delta_x = twist * publish_period                     (command_in_type: speed_units)
    J       = current_state->getJacobian(group)          (UNWEIGHTED [v; w], tip-link origin)
    svd     = JacobiSVD(J);  pinv = V S^-1 U^T            (plain pseudo-inverse, no damping)
    delta_theta = pinv * delta_x
    delta_theta *= velocityScalingFactorForSingularity(...)
  velocityScalingFactorForSingularity():
    u = last column of U;  cond0 = s_max/s_min
    look-ahead: q' = q + pinv*(u/100); cond' = cond(J(q'));  if cond0 >= cond' : u = -u
    dot = u . delta_x   (>0  => approaching)
    upper = hard_stop (30)                                   if dot > 0
          = (hard_stop - lower) * leaving_mult + lower (=43)  otherwise
    Humble (servo_calcs.cpp after PR #620, default here, variant='humble'):
      if lower < cond0 < upper:  scale = 1 - (cond0-lower)/(upper-lower)
      elif cond0 > upper:        scale = 0   (HALT_FOR_SINGULARITY)
      => approaching: linear ramp 17->30, halt above 30;
         leaving:     linear ramp 17->43, halt above 43  (cannot leave from cond > 43!)
    Iron/Jazzy/Rolling utilities.cpp (variant='rolling'):
      ramp only while lower < cond0 < hard_stop (slope uses `upper`), HALT whenever cond0 >= hard_stop,
      in either direction.
    (variant='humble_quirk' = an earlier reading of the Humble code where leaving with
     30 <= cond0 <= 43 got scale 1; kept only for comparison.)
  internalServoUpdate():
    applyJointUpdate: pos = q + delta_theta, Butterworth LPF on positions (optional here),
                      vel = delta_theta / period
    enforceVelocityLimits: uniform scale s = min_i vmax_i/|vel_i|, pos -= (1-s) vel period
    enforcePositionLimits: if a joint is outside [lo+margin, hi-margin] (margin 0.1) and its
                      velocity points further out -> suddenHalt (halt_all_joints_in_cartesian_mode:
                      true => ALL joints are reset to the current state).
  zero (non-stale) command: republish last command with zero velocity  -> hold.

State: like the real system, `q` (the previous published command, echoed on /joint_states)
is the robot state each cycle.

The Humble Butterworth position filter (low_pass_filter_coeff = 2.0) is implemented but
OFF by default: with the command echoed back as the measured state it is a 2-tap IIR on
the integrated command that, in steady state, moves the joints at 2/(c+2) = 1/2 of the
commanded speed.  That artifact is unrelated to singularity handling and would hide it,
so the headline numbers use lpf_coeff=0 (the generous setting).  See NOTES.md for the
numbers with it on.
"""

import numpy as np


class MoveItLike:
    def __init__(self, kin, dt, lower_singularity_threshold=17.0,
                 hard_stop_singularity_threshold=30.0,
                 leaving_singularity_threshold_multiplier=2.0,
                 joint_limit_margin=0.1, halt_all_joints_in_cartesian_mode=True,
                 lpf_coeff=0.0, variant='humble'):
        self.kin, self.dt = kin, dt
        self.lo_th = lower_singularity_threshold
        self.hard_th = hard_stop_singularity_threshold
        self.leave_mult = leaving_singularity_threshold_multiplier
        self.margin = joint_limit_margin
        self.halt_all = halt_all_joints_in_cartesian_mode
        self.c = lpf_coeff
        self.variant = variant
        self.vmax = kin.vmax

    def reset(self, q0):
        self._reset_filter(np.asarray(q0, float))
        self.status = 'NO_WARNING'

    # Butterworth (moveit_servo ButterworthFilter, FILTER_LENGTH = 2)
    def _reset_filter(self, q):
        self.m0 = q.copy()
        self.m1 = q.copy()
        self.yf = q.copy()

    def _filter(self, x):
        if self.c <= 0:
            return x
        self.m1, self.m0 = self.m0, x.copy()
        self.yf = (self.m1 + self.m0 - (1.0 - self.c) * self.yf) / (1.0 + self.c)
        return self.yf.copy()

    @staticmethod
    def _cond(S):
        return S[0] / S[-1] if S[-1] > 0 else np.inf

    def _sing_scale(self, q, delta_x, U, S, pinv):
        u = U[:, -1].copy()
        ini = self._cond(S)
        with np.errstate(all='ignore'):
            q_new = q + pinv @ (u / 100.0)
            if np.all(np.isfinite(q_new)):
                new = self._cond(np.linalg.svd(self.kin.jacobian(q_new), compute_uv=False))
            else:
                new = np.nan
        if ini >= new:                       # NaN compares False -> no flip (as in C++)
            u = -u
        dot = float(u @ delta_x)
        upper = self.hard_th if dot > 0 else \
            (self.hard_th - self.lo_th) * self.leave_mult + self.lo_th
        scale = 1.0
        self.status = 'NO_WARNING'
        if self.variant == 'humble':
            in_band, halt = self.lo_th < ini < upper, ini > upper
        elif self.variant == 'rolling':
            in_band, halt = self.lo_th < ini < self.hard_th, not ini < self.hard_th
        else:  # 'humble_quirk'
            in_band, halt = self.lo_th < ini < self.hard_th, ini > upper
        if in_band:
            scale = 1.0 - (ini - self.lo_th) / (upper - self.lo_th)
            self.status = 'DECEL_APPROACH' if dot > 0 else 'DECEL_LEAVING'
        elif halt:
            scale = 0.0
            self.status = 'HALT_FOR_SINGULARITY'
        return scale

    def step(self, q, twist):
        q = np.asarray(q, float)
        twist = np.asarray(twist, float)
        if not np.any(twist):
            # zero command: republish last command (= q), keep filter in sync with the state
            self._reset_filter(q)
            return q.copy()
        dt = self.dt
        delta_x = twist * dt
        J = self.kin.jacobian(q)
        U, S, Vt = np.linalg.svd(J)
        with np.errstate(all='ignore'):
            pinv = Vt.T @ np.diag(1.0 / S) @ U.T
            dtheta = pinv @ delta_x
        scale = self._sing_scale(q, delta_x, U, S, pinv)
        if scale == 0.0:
            dtheta = np.zeros(6)            # 1e17 * 0 = 0 in the C++; avoid inf*0 here
        else:
            dtheta = dtheta * scale
        if not np.all(np.isfinite(dtheta)):
            dtheta = np.zeros(6)
        # applyJointUpdate
        pos = self._filter(q + dtheta)
        vel = dtheta / dt
        # enforceVelocityLimits (uniform)
        s = 1.0
        for i in range(6):
            if vel[i] != 0.0:
                b = min(max(vel[i], -self.vmax[i]), self.vmax[i])
                s = min(s, b / vel[i])
        if s < 1.0:
            pos = pos - (1.0 - s) * vel * dt
            vel = vel * s
        # enforcePositionLimits
        lo, hi = self.kin.lower, self.kin.upper
        halt = []
        for i in range(6):
            if not (lo[i] + self.margin <= q[i] <= hi[i] - self.margin):
                if (vel[i] < 0 and q[i] < lo[i] + self.margin) or (vel[i] > 0 and q[i] > hi[i] - self.margin):
                    halt.append(i)
        if halt:
            self.status = 'JOINT_BOUND'
            idx = range(6) if self.halt_all else halt
            for i in idx:
                pos[i] = q[i]
        return pos


def make_solver(kin, dt, **params):
    return MoveItLike(kin, dt, **params)
