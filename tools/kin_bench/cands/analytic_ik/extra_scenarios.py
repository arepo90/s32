"""Extra self-made validation scenarios (NOT the holdout). Same format as bench/scenarios.py."""
import numpy as np
from scipy.optimize import brentq
V, W = 0.15, 0.5
O = np.zeros(3); X, Y, Z = np.eye(3)

def _segs(*items):
    return [(d, np.asarray(v, float), np.asarray(w, float)) for d, v, w in items]

def build(kin):
    Rw = kin.R_world_base
    sc = {}
    # wrist centre EXACTLY on the J1 axis
    def f(q2):
        q = np.array([0.0, q2, 1.34, 0, 0.7, 0]); wc = kin.wrist_center(q); return wc[0]
    q2 = brentq(f, -1.2, -0.3)
    qs = [0.0, q2, 1.34, 0.0, 0.7, 0.0]
    sc['shoulder_exact'] = dict(q0=qs, segs=_segs((1.5, V * Y, O), (1.5, -V * Y, O), (0.5, O, O)))
    q2b = brentq(lambda q2: kin.wrist_center(np.array([0.0, q2, 1.34, 0.5, 0.7, 0.5]))[0], -1.2, -0.3)
    sc['shoulder_exact_w'] = dict(q0=[0.0, q2b, 1.34, 0.5, 0.7, 0.5], segs=_segs((1.5, V * Y, O), (1.5, -V * Y, O), (0.5, O, O)))
    sc['shoulder_exact_x'] = dict(q0=qs, segs=_segs((1.5, V * X, O), (1.5, -V * X, O), (0.5, O, O)))
    # boot pose, rotation about the lost axis a4 x a5
    _, z, _ = kin.frames(np.zeros(6)); lost = np.cross(z[3], z[4]); lost = Rw @ (lost / np.linalg.norm(lost))
    sc['boot_lost'] = dict(q0=[0.0] * 6, segs=_segs((3.0, O, W * lost), (0.5, O, O)))
    sc['boot_lost_neg'] = dict(q0=[0.0] * 6, segs=_segs((3.0, O, -W * lost), (0.5, O, O)))
    # mixed translation + lost rotation from an exact wrist singularity
    q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
    _, z, _ = kin.frames(np.array(q)); lost = np.cross(z[3], z[4]); lost = Rw @ (lost / np.linalg.norm(lost))
    sc['mixed_lost'] = dict(q0=q, segs=_segs((2.0, V * X, W * lost), (0.5, O, O)))
    # near full stretch inward / outward
    sc['stretch_in'] = dict(q0=[0.0, -2.2, 2.95, 0.0, -0.5, 0.0], segs=_segs((1.0, -V * X, O), (1.0, V * X, O), (0.5, O, O)))
    sc['ready_down_rot'] = dict(q0=[0.0, -1.7, 0.969, 0.0, -0.9, 0.0], segs=_segs((2.0, -V * Z, W * Y), (0.5, O, O)))
    return sc
