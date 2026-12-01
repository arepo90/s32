"""Extra scenarios for ablations (NOT part of the benchmark): exact-singularity starts.
stretch_exact_in : elbow EXACTLY stretched (q3 = q3s), command inward along the arm (radial),
                   i.e. the direction that is first-order lost at full stretch.
wrist_exact_lost : copy of wrist_lost_dir_exact.
zero_lost        : boot pose q=0, rotate about the wrist's lost axis a4 x a5."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def build(kin):
    from solver import NLPPose
    q3s = NLPPose(kin, 0.01).q3_stretch
    Rw = kin.R_world_base
    sc = {}
    q = np.array([0.0, -1.2, q3s, 0.0, -0.6, 0.0])
    _, z, p = kin.frames(q)
    wc = p[4]; sh = p[1]
    radial = wc - sh - np.dot(wc - sh, z[1]) * z[1]
    radial = Rw @ (radial / np.linalg.norm(radial))
    sc['stretch_exact_in'] = dict(q0=list(q), segs=[(1.5, -0.1 * radial, np.zeros(3)), (0.5, np.zeros(3), np.zeros(3))])
    for name, q in [('wrist_exact_lost', [0.0, -1.7, 0.969, 0.8, 0.0, 0.0]), ('zero_lost', [0.0] * 6)]:
        _, z, _ = kin.frames(np.array(q))
        lost = np.cross(z[3], z[4]); lost = Rw @ (lost / np.linalg.norm(lost))
        sc[name] = dict(q0=q, segs=[(3.0, np.zeros(3), 0.5 * lost), (0.5, np.zeros(3), np.zeros(3))])
    return sc
