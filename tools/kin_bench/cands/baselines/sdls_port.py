"""Baseline (a): faithful port of arm_teleop/sdls_servo.py (the user's SDLS servo).

Ported 1:1 from SdlsServo._loop() + SdlsServo._cartesian_step() with the
config/servo_params.yaml defaults. Stripped: ROS I/O, services, go-to-pose,
FCL collision gate, analytic-IK servo mode (ik_servo: false in the yaml), joint
jog. Nothing has been "improved" -- quirks are reproduced on purpose:

  * per-mode SDLS:  dq = sum_i s_i/(s_i^2+lam_i^2) (u_i . dxw) v_i,
    lam_i^2 = (1-(s_i/s0)^2) lam_max^2 for s_i < s0, else 0   (unit-weighted J, L=char_length)
  * CLIK pose-feedback leash: reference pose integrates the commanded twist,
    v = v_cmd + k*(e), e leashed to 5 cm / 0.2 rad (reference dragged along).
  * uniform (direction-preserving) clamp of |dq| to max_joint_speed,
  * THEN per-joint linear slow-down inside joint_limit_scale_zone (direction distorting),
  * THEN a hard clip to [lower+margin, upper-margin] applied on EVERY tick
    (also while idle).  Note: the original starts from initial_positions = 0,
    where J2 (upper=0) and J3 (lower=0) are inside the 0.1 rad margin, so the very
    first tick snaps them 0.1 rad inward.  This is reproduced, not hidden.

The bench gives the twist in physical units (m/s, rad/s) in base_link; the
original receives a [-1,1] stick and multiplies by max_linear/rotational_speed.
We feed the physical twist straight through (no +-1 clip), i.e. equivalent to a
stick normalised by those speeds.  Set clip_stick=True to also reproduce the
per-component clip at 0.15 m/s / 0.5 rad/s (only matters for the 2x-speed
random scenario).
"""

import numpy as np


def _skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3) + _skew(w)
    k = w / th
    K = _skew(k)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _log_so3(R):
    cos_th = max(-1.0, min(1.0, (np.trace(R) - 1.0) * 0.5))
    th = np.arccos(cos_th)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return 0.5 * v
    return (th / (2.0 * np.sin(th))) * v


class SdlsPort:
    def __init__(self, kin, dt,
                 # config/servo_params.yaml defaults
                 sigma_threshold=0.05, lambda_max=0.04, char_length=0.25,
                 max_linear_speed=0.15, max_rotational_speed=0.5, max_joint_speed=1.5,
                 joint_limit_margin=0.1, joint_limit_scale_zone=0.4,
                 smoothing_alpha=1.0,
                 pose_feedback=True, k_pos=5.0, k_ori=5.0,
                 max_pos_error=0.05, max_ori_error=0.20,
                 clip_stick=False):
        self.kin, self.dt = kin, dt
        self.sigma0, self.lambda_max, self.L = sigma_threshold, lambda_max, char_length
        self.max_lin, self.max_rot, self.max_jvel = max_linear_speed, max_rotational_speed, max_joint_speed
        self.jl_margin, self.jl_zone = joint_limit_margin, joint_limit_scale_zone
        self.alpha = smoothing_alpha
        self.pose_feedback = pose_feedback
        self.k_pos, self.k_ori = k_pos, k_ori
        self.max_pos_err, self.max_ori_err = max_pos_error, max_ori_error
        self.clip_stick = clip_stick
        self._W = np.diag([1.0, 1.0, 1.0, self.L, self.L, self.L])
        self.n = 6

    def reset(self, q0):
        self._filtered = np.zeros(6)
        self._ref_valid = False
        self._p_ref = np.zeros(3)
        self._R_ref = np.eye(3)
        self.status = 0

    # ---- SdlsServo._cartesian_step (frame == base_frame) ----
    def _cartesian_step(self, q, twist, dt):
        self._filtered = self.alpha * twist + (1.0 - self.alpha) * self._filtered
        cmd = self._filtered
        v_cmd = np.empty(6)
        if self.clip_stick:
            v_cmd[:3] = np.clip(cmd[:3] / self.max_lin, -1.0, 1.0) * self.max_lin
            v_cmd[3:] = np.clip(cmd[3:] / self.max_rot, -1.0, 1.0) * self.max_rot
        else:
            v_cmd[:] = cmd

        T = self.kin.fk(q)
        p_cur, R_cur = T[:3, 3], T[:3, :3]

        v = v_cmd.copy()
        if self.pose_feedback:
            if not self._ref_valid:
                self._p_ref, self._R_ref, self._ref_valid = p_cur.copy(), R_cur.copy(), True
            self._p_ref = self._p_ref + v_cmd[:3] * dt
            self._R_ref = _exp_so3(v_cmd[3:] * dt) @ self._R_ref

            e_pos = self._p_ref - p_cur
            npos = float(np.linalg.norm(e_pos))
            if npos > self.max_pos_err:
                self._p_ref = p_cur + e_pos * (self.max_pos_err / npos)
                e_pos = self._p_ref - p_cur
            e_ori = _log_so3(self._R_ref @ R_cur.T)
            nori = float(np.linalg.norm(e_ori))
            if nori > self.max_ori_err:
                e_ori = e_ori * (self.max_ori_err / nori)
                self._R_ref = _exp_so3(e_ori) @ R_cur
            v[:3] = v_cmd[:3] + self.k_pos * e_pos
            v[3:] = v_cmd[3:] + self.k_ori * e_ori

        if not np.any(v):
            return np.zeros(self.n), 0

        Jw = self._W @ self.kin.jacobian(q)
        dxw = self._W @ v
        U, S, Vt = np.linalg.svd(Jw, full_matrices=False)

        dq = np.zeros(self.n)
        for i in range(S.shape[0]):
            s = S[i]
            if s >= self.sigma0:
                lam2 = 0.0
            else:
                r = s / self.sigma0 if self.sigma0 > 0 else 0.0
                lam2 = (1.0 - r * r) * self.lambda_max ** 2
            f = s / (s * s + lam2) if (s * s + lam2) > 1e-12 else 0.0
            dq += f * float(U[:, i] @ dxw) * Vt[i, :]
        status = 1 if S[-1] < self.sigma0 else 0

        peak = float(np.max(np.abs(dq)))
        if peak > self.max_jvel:
            dq *= self.max_jvel / peak

        for i in range(self.n):
            lo = q[i] - self.kin.lower[i]
            hi = self.kin.upper[i] - q[i]
            if dq[i] < 0 and lo < self.jl_zone:
                dq[i] *= max(lo / self.jl_zone, 0.0)
                if lo < self.jl_margin:
                    status = 5
            elif dq[i] > 0 and hi < self.jl_zone:
                dq[i] *= max(hi / self.jl_zone, 0.0)
                if hi < self.jl_margin:
                    status = 5
        return dq * dt, status

    # ---- SdlsServo._loop (no path / jog / collision / fault) ----
    def step(self, q, twist):
        q = np.asarray(q, float)
        dq, self.status = self._cartesian_step(q, np.asarray(twist, float), self.dt)
        return np.clip(q + dq, self.kin.lower + self.jl_margin, self.kin.upper - self.jl_margin)


def make_solver(kin, dt, **params):
    return SdlsPort(kin, dt, **params)
