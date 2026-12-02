"""Fine stick HELD longer than the 1.5 s gate window near a straight wrist, and tapped.

  python3 wrist_hold.py <merged|base>
Pose = gates' fine pose q0 = [0,-1.7,0.969,0,0.02,0]. Directions = the 4 gate probes (ty, rz, rx, -tz)
plus the exact lost axis. For each stick s and hold T: whip over the whole hold, J4 peak rate, time of the
first |qd4| > 0.5 rad/s, J4 travel, progress. 'tap' = 0.25 s pushes separated by 0.6 s releases (node resets).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

which = sys.argv[1]
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
kin = ns.ArmKin()
mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
q0 = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0])
Rw = kin.R_world_base
z = kin.frames(q0)[1]
lost = np.cross(z[3], z[4])
lost = Rw @ (lost / np.linalg.norm(lost))
X, Y, Z = np.eye(3)
O = np.zeros(3)
DIRS = {'ty': (Y, O), 'rz': (O, Z), 'rx': (O, X), '-tz': (-Z, O), 'lost': (O, lost)}


def summarise(r, tag, s, T, name):
    Q, TW, MODE = r['Q'], r['TW'], r['MODE']
    qd = np.diff(Q, axis=0) / ns.DT
    act = [k for k, m in enumerate(MODE) if m == 'active']
    cd = al = jt = tm = 0.0
    for k in act:
        x = ns.WT * ns.tool_delta(kin, Q[k], Q[k + 1])
        jt += float(np.sum(np.abs(Q[k + 1] - Q[k])))
        tm += float(np.linalg.norm(x))
        wc = ns.WT * TW[k] * ns.DT
        nc = np.linalg.norm(wc)
        if nc > 1e-6:
            cd += nc
            al += float(x @ wc) / nc
    fast = np.where(np.abs(qd[:, 3]) > 0.5)[0]
    print(json.dumps(dict(which=which, mode=tag, s=s, T=T, dir=name, progress=round(al / cd, 3),
                          whip=round(jt / max(tm, 1e-9), 1), j4_peak=round(float(np.max(np.abs(qd[:, 3]))), 3),
                          j6_peak=round(float(np.max(np.abs(qd[:, 5]))), 3),
                          t_first_fast=round(float(fast[0]) * ns.DT, 2) if len(fast) else None,
                          j4_travel=round(float(np.sum(np.abs(np.diff(Q[:, 3])))), 3),
                          tool_moved_m=round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3])), 4),
                          resets=r['node'].resets)), flush=True)


for name, (ev, ew) in DIRS.items():
    for s in (0.03, 0.05, 0.10, 0.20, 0.30):
        for T in (1.5, 4.0, 8.0):
            r = ns.drive(mod, kin, q0, [(T, s * ns.V * ev, s * ns.WR * ew), (0.6, O, O)], params)
            summarise(r, 'hold', s, T, name)
        segs = []
        for _ in range(10):
            segs += [(0.25, s * ns.V * ev, s * ns.WR * ew), (0.6, O, O)]
        r = ns.drive(mod, kin, q0, segs, params)
        summarise(r, 'tap', s, 2.5, name)
