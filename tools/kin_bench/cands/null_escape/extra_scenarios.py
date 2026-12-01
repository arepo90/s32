"""Extra generality checks (my own, not the benchmark): exact shoulder / exact stretch /
symmetric wrist tie / boot-pose lost-direction commands. Same format as bench/scenarios.py."""
import numpy as np
V, W = 0.15, 0.5
O = np.zeros(3)


def _segs(*items):
    return [(d, np.asarray(v, float), np.asarray(w, float)) for d, v, w in items]


def build(kin):
    Rw = kin.R_world_base

    def wa(b):
        v = Rw @ b
        return v / np.linalg.norm(v)

    def axes(q):
        return kin.frames(np.asarray(q, float))[1]

    sc = {}
    q = [0.0, -0.6822, 1.34, 0.0, 0.7, 0.0]          # wrist centre exactly on J1 axis
    _, z, p = kin.frames(np.array(q))
    lat = wa(np.cross(z[0], kin.wrist_center(np.array(q)) - p[1]))
    sc['x_shoulder_exact'] = dict(q0=q, segs=_segs((1.5, V * lat, O), (1.5, -V * lat, O), (0.5, O, O)))
    up = wa(z[0])
    sc['x_shoulder_exact_up'] = dict(q0=q, segs=_segs((1.0, V * up, O), (1.0, V * lat, O), (0.5, O, O)))
    q = [0.0, -1.2, 2.9727, 0.0, -0.5, 0.0]          # elbow exactly stretched
    wc = kin.wrist_center(np.array(q)); d = wc - p[0]; d = d - (d @ z[0]) * z[0]
    rad = wa(d)
    sc['x_stretch_in'] = dict(q0=q, segs=_segs((1.5, -V * rad, O), (1.0, V * rad, O), (1.0, -V * rad, O), (0.5, O, O)))
    sc['x_stretch_out'] = dict(q0=q, segs=_segs((1.5, V * rad, O), (1.0, -V * rad, O), (0.5, O, O)))
    q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]            # symmetric exact wrist tie
    zz = axes(q); lost = wa(np.cross(zz[3], zz[4]))
    sc['x_wrist_sym'] = dict(q0=q, segs=_segs((2.0, O, W * lost), (2.0, O, -W * lost), (0.5, O, O)))
    sc['x_wrist_mixed'] = dict(q0=q, segs=_segs((2.0, V * np.array([1, 0, 0]), 0.6 * W * lost), (0.5, O, O)))
    zz = axes([0.0] * 6); lost0 = wa(np.cross(zz[3], zz[4]))
    sc['x_boot_lost'] = dict(q0=[0.0] * 6, segs=_segs((2.0, O, W * lost0), (1.0, V * np.array([0, 0, 1]), O), (0.5, O, O)))
    sc['x_boot_down'] = dict(q0=[0.0] * 6, segs=_segs((1.0, -V * np.array([0, 0, 1]), O), (1.0, V * np.array([1, 0, 0]), O), (0.5, O, O)))
    q = [0.3, -0.4, 0.08, 0.5, 0.4, -0.3]            # near-folded elbow
    sc['x_folded'] = dict(q0=q, segs=_segs((1.0, V * np.array([1, 0, 0]), O), (1.0, V * np.array([0, 1, 0]), O), (1.0, V * np.array([0, 0, -1]), O), (0.5, O, O)))
    return sc
