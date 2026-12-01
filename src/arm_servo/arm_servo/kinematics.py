"""Pure-numpy forward kinematics + geometric Jacobian for a serial revolute arm.

The chain is traced from a URDF string (the same ``robot_description`` that
robot_state_publisher serves), so this always matches what RViz shows.

Conventions, shared by every solver in ``arm_servo.solvers``:

* Twists are expressed in the arm's ``base`` frame: ``[vx, vy, vz, wx, wy, wz]``
  = linear velocity of the tip-frame origin and angular velocity of the tip
  frame (m/s, rad/s).
* ``jacobian(q)`` is the 6xN geometric Jacobian mapping qdot to that twist.
* ``R_world_base`` rotates base-frame vectors into the operator's command frame
  (``world_link``, z-up). On dicerox, base_link is mounted upside down, so this
  is a pi rotation about x.
"""

import xml.etree.ElementTree as ET

import numpy as np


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


def _origin_T(joint):
    T = np.eye(4)
    o = joint.find('origin')
    if o is not None:
        T[:3, :3] = rpy_to_R(*[float(v) for v in o.get('rpy', '0 0 0').split()])
        T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
    return T


class ArmKin:
    """FK + Jacobian for the actuated chain ``base -> tip`` of a URDF.

    Fixed joints inside the chain are folded into the next actuated joint's
    origin; fixed joints after the last actuated joint become ``T_tip``.
    """

    def __init__(self, urdf_xml, base='base_link', tip='Link6', world='world_link', max_joint_speed=1.5):
        root = ET.fromstring(urdf_xml)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}

        path, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f'no kinematic path from "{base}" to "{tip}" (stuck at "{link}")')
            path.append(by_child[link])
            link = by_child[link].find('parent').get('link')
        path.reverse()

        self.joint_names, self.origins, self.axes, lo, hi = [], [], [], [], []
        pending = np.eye(4)
        for j in path:
            if j.get('type') in ('revolute', 'continuous'):
                self.origins.append(pending @ _origin_T(j))
                pending = np.eye(4)
                ax_el = j.find('axis')
                a = np.array([float(v) for v in (ax_el.get('xyz') if ax_el is not None else '1 0 0').split()])
                self.axes.append(a / np.linalg.norm(a))
                self.joint_names.append(j.get('name'))
                lim = j.find('limit')
                if j.get('type') == 'continuous' or lim is None:
                    lo.append(-np.pi)
                    hi.append(np.pi)
                else:
                    lo.append(float(lim.get('lower')))
                    hi.append(float(lim.get('upper')))
            elif j.get('type') == 'fixed':
                pending = pending @ _origin_T(j)
            else:
                raise ValueError(f'unsupported joint type "{j.get("type")}" on {j.get("name")}')
        self.T_tip = pending
        self.n = len(self.joint_names)
        self.lower = np.array(lo)
        self.upper = np.array(hi)
        self.vmax = np.full(self.n, float(max_joint_speed))

        # Command (world) frame -> base: must be a fixed-joint path.
        T, link = np.eye(4), base
        while link != world:
            if link not in by_child:
                raise ValueError(f'"{world}" is not an ancestor of "{base}"')
            j = by_child[link]
            if j.get('type') != 'fixed':
                raise ValueError(f'{j.get("name")} between "{world}" and "{base}" is not fixed')
            T = _origin_T(j) @ T
            link = j.find('parent').get('link')
        self.T_world_base = T
        self.R_world_base = T[:3, :3].copy()

    def frames(self, q):
        """(T_tip, z, p): z[i]/p[i] = base-frame axis/origin of joint i before its rotation."""
        T = np.eye(4)
        z = np.zeros((self.n, 3))
        p = np.zeros((self.n, 3))
        for i in range(self.n):
            T = T @ self.origins[i]
            z[i] = T[:3, :3] @ self.axes[i]
            p[i] = T[:3, 3]
            Tq = np.eye(4)
            Tq[:3, :3] = axis_angle_R(self.axes[i], q[i])
            T = T @ Tq
        return T @ self.T_tip, z, p

    def fk(self, q):
        return self.frames(q)[0]

    def jacobian(self, q):
        T, z, p = self.frames(q)
        pe = T[:3, 3]
        J = np.zeros((6, self.n))
        for i in range(self.n):
            J[:3, i] = np.cross(z[i], pe - p[i])
            J[3:, i] = z[i]
        return J

    def wrist_center(self, q):
        """Origin of joint 5 (where the J4/J5/J6 axes meet on a spherical wrist)."""
        return self.frames(q)[2][4]

    def pose_error(self, T_target, T_cur):
        """6-vector [dp; dtheta] (base frame) taking T_cur to T_target."""
        dp = T_target[:3, 3] - T_cur[:3, 3]
        dR = T_target[:3, :3] @ T_cur[:3, :3].T
        return np.concatenate([dp, rot_log(dR)])

    def sigma_min(self, q, char_length=0.25):
        """Smallest singular value of the Jacobian with angular rows scaled by char_length (m)."""
        J = self.jacobian(q)
        J[3:] *= char_length
        return float(np.linalg.svd(J, compute_uv=False)[-1])
