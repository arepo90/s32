"""Fast FK / Jacobian / joint-space inertia for the dicerox arm.

Same origins/axes as the shared bench ArmKin (copied at construction), plus the
URDF <inertial> blocks (which ArmKin does not parse) for the link-inertia-like
virtual mass. All dicerox joint axes are +/-z in their joint frame, so each joint
rotation is a cheap planar column mix instead of a Rodrigues 3x3 product.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_inertias(urdf_path, names=('Link1', 'Link2', 'Link3', 'Link4', 'Link5', 'Link6')):
    root = ET.parse(urdf_path).getroot()
    links = {l.get('name'): l for l in root.findall('link')}
    out = []
    for n in names:
        i = links[n].find('inertial')
        o = i.find('origin')
        xyz = np.array([float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()])
        rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
        m = float(i.find('mass').get('value'))
        a = i.find('inertia').attrib
        I = np.array([[float(a['ixx']), float(a['ixy']), float(a['ixz'])],
                      [float(a['ixy']), float(a['iyy']), float(a['iyz'])],
                      [float(a['ixz']), float(a['iyz']), float(a['izz'])]])
        Rc = _rpy(*rpy)
        out.append((m, xyz, Rc @ I @ Rc.T))
    return out


class FastKin:
    def __init__(self, kin, urdf_path=None):
        self.Ro = [T[:3, :3].copy() for T in kin.origins]
        self.po = [T[:3, 3].copy() for T in kin.origins]
        self.sgn = []
        for a in kin.axes:
            assert abs(a[0]) < 1e-12 and abs(a[1]) < 1e-12, 'fastkin assumes +/-z joint axes'
            self.sgn.append(1.0 if a[2] > 0 else -1.0)
        self.inert = load_inertias(urdf_path) if urdf_path is not None else None

    def frames(self, q):
        """R_ee, p_ee, z[6] (world axes), pj[6] joint origins, Rl[6], pl[6] link frames."""
        R = np.eye(3)
        p = np.zeros(3)
        z = np.empty((6, 3))
        pj = np.empty((6, 3))
        Rl, pl = [], []
        for i in range(6):
            p = p + R @ self.po[i]
            R = R @ self.Ro[i]
            z[i] = self.sgn[i] * R[:, 2]
            pj[i] = p
            th = self.sgn[i] * q[i]
            c, s = math.cos(th), math.sin(th)
            Rn = np.empty((3, 3))
            Rn[:, 0] = c * R[:, 0] + s * R[:, 1]
            Rn[:, 1] = c * R[:, 1] - s * R[:, 0]
            Rn[:, 2] = R[:, 2]
            R = Rn
            Rl.append(R)
            pl.append(p)
        return R, p, z, pj, Rl, pl

    def fk_jac(self, q):
        R, pe, z, pj, Rl, pl = self.frames(q)
        J = np.empty((6, 6))
        J[:3] = np.cross(z, pe - pj).T
        J[3:] = z.T
        return R, pe, J, (z, pj, Rl, pl)

    def inertia(self, fr):
        """Joint-space inertia M(q) = sum_k m_k Jv_k^T Jv_k + Jw_k^T I_k Jw_k (link-COM Jacobians)."""
        z, pj, Rl, pl = fr
        M = np.zeros((6, 6))
        for k in range(6):
            m, c_loc, I_loc = self.inert[k]
            c = pl[k] + Rl[k] @ c_loc
            Ik = Rl[k] @ I_loc @ Rl[k].T
            Jv = np.cross(z[:k + 1], c - pj[:k + 1]).T
            Jw = z[:k + 1].T
            M[:k + 1, :k + 1] += m * (Jv.T @ Jv) + Jw.T @ Ik @ Jw
        return M
