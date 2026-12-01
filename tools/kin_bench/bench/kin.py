"""Pure-numpy kinematics for the dicerox 6R arm, parsed from the real URDF.

Shared by every candidate solver and by the benchmark harness so all candidates
see identical FK / Jacobians. Frame conventions:

* All twists are expressed in ``base_link`` (the arm's mounting frame).
  NOTE: base_link is mounted upside-down under world_link (rpy = [pi, 0, 0]),
  so base_link +z points DOWN in the world. ``R_world_base`` is provided if a
  solver wants to reason in the z-up world frame.
* Twist layout is [vx, vy, vz, wx, wy, wz]: linear velocity of the Link6 origin
  and angular velocity of Link6, both in base_link (m/s, rad/s).
* ``jacobian(q)`` is the 6x6 geometric Jacobian mapping qdot -> that twist.
"""

import os
import xml.etree.ElementTree as ET

import numpy as np

URDF_PATH = os.environ.get(
    'ARM_URDF', '/home/arepo/s32/src/arm_description/urdf/dicerox_full.urdf')
JOINT_NAMES = ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5', 'Joint6']


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_R(axis, angle):
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rot_log(R):
    """Rotation matrix -> rotation vector (axis * angle), robust near 0 and pi."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-4:
        # axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        k = np.argmax(np.diag(A))
        ax = A[:, k] / np.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return th / (2.0 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rot_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    return axis_angle_R(w / th, th)


class ArmKin:
    def __init__(self, urdf_path=URDF_PATH):
        root = ET.parse(urdf_path).getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}
        self.origins, self.axes, lo, hi, vel = [], [], [], [], []
        for n in JOINT_NAMES:
            j = joints[n]
            o = j.find('origin')
            T = np.eye(4)
            T[:3, :3] = rpy_to_R(*[float(v) for v in o.get('rpy', '0 0 0').split()])
            T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
            self.origins.append(T)
            a = np.array([float(v) for v in j.find('axis').get('xyz').split()])
            self.axes.append(a / np.linalg.norm(a))
            lim = j.find('limit')
            lo.append(float(lim.get('lower')))
            hi.append(float(lim.get('upper')))
        base_j = joints['world_link_to_base_link'].find('origin')
        self.R_world_base = rpy_to_R(*[float(v) for v in base_j.get('rpy').split()])
        self.n = 6
        self.joint_names = list(JOINT_NAMES)
        self.lower = np.array(lo)
        self.upper = np.array(hi)
        # Hardware-ish joint speed ceiling used by the benchmark (rad/s).
        self.vmax = np.full(6, 1.5)

    def frames(self, q):
        """Return (T_ee, z, p): world(base) axis z[i] and origin p[i] of joint i
        before its own rotation, plus the Link6 pose."""
        T = np.eye(4)
        z = np.zeros((6, 3))
        p = np.zeros((6, 3))
        for i in range(6):
            T = T @ self.origins[i]
            z[i] = T[:3, :3] @ self.axes[i]
            p[i] = T[:3, 3]
            Tq = np.eye(4)
            Tq[:3, :3] = axis_angle_R(self.axes[i], q[i])
            T = T @ Tq
        return T, z, p

    def fk(self, q):
        return self.frames(q)[0]

    def jacobian(self, q):
        T, z, p = self.frames(q)
        pe = T[:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(z[i], pe - p[i])
            J[3:, i] = z[i]
        return J

    def wrist_center(self, q):
        """Intersection of the J4/J5/J6 axes (= origin of joint 5)."""
        return self.frames(q)[2][4]

    def pose_error(self, T_target, T_cur):
        """6-vector [dp; dtheta] (base frame) taking T_cur to T_target."""
        dp = T_target[:3, 3] - T_cur[:3, 3]
        dR = T_target[:3, :3] @ T_cur[:3, :3].T
        return np.concatenate([dp, rot_log(dR)])
