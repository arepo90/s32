"""Fine stick (1/3/10/30 %) in 12 directions at random poses across the workspace, merged vs base.

  python3 fine_everywhere.py <merged|base> <seed> <nposes> > out.jsonl
Each episode: fresh node at the pose, 1.5 s held stick (ramped), metrics as gates.metrics (progress/off/whip)
plus max |dq4|+|dq6| travel and unasked motion (rotation during a translation command, translation during
a rotation command, m / rad per s).
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

which, seed, npose = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
kin = ns.ArmKin()
mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
rng = np.random.default_rng(seed)
lo, hi = kin.lower + 0.15, kin.upper - 0.15
DIRS = []
for ax in range(3):
    for sg in (1, -1):
        e = np.zeros(3)
        e[ax] = sg
        DIRS.append(('v' + 'xyz'[ax] + '+-'[sg < 0], e, np.zeros(3)))
        DIRS.append(('w' + 'xyz'[ax] + '+-'[sg < 0], np.zeros(3), e))
poses = []
while len(poses) < npose:
    q = rng.uniform(lo, hi)
    if rng.random() < 0.3:
        q[4] = rng.uniform(-0.05, 0.05)       # bias some poses to a near-straight wrist
    poses.append(q)
for pi, q0 in enumerate(poses):
    smin = float(np.linalg.svd(ns.WT[:, None] * kin.jacobian(q0), compute_uv=False)[-1])
    for s in (0.01, 0.03, 0.10, 0.30):
        for name, ev, ew in DIRS:
            r = ns.drive(mod, kin, q0, [(1.5, s * ns.V * ev, s * ns.WR * ew), (0.6, np.zeros(3), np.zeros(3))])
            Q, TW = r['Q'], r['TW']
            n = 150
            cd = al = of = jt = tm = 0.0
            un = 0.0
            for k in range(n):
                x = ns.tool_delta(kin, Q[k], Q[k + 1])
                xa = ns.WT * x
                jt += float(np.sum(np.abs(Q[k + 1] - Q[k])))
                tm += float(np.linalg.norm(xa))
                wc = ns.WT * TW[k] * ns.DT
                nc = np.linalg.norm(wc)
                if nc > 1e-4 * ns.DT:
                    a = float(xa @ wc) / nc
                    cd += nc
                    al += a
                    of += float(np.linalg.norm(xa - a * wc / nc))
                un += float(np.linalg.norm(x[3:] if name[0] == 'v' else x[:3]))
            post = float(np.linalg.norm(ns.WT * ns.tool_delta(kin, Q[n], Q[-1])))
            print(json.dumps(dict(which=which, pose=pi, q0=[round(float(v), 3) for v in q0], smin=round(smin, 4),
                                  s=s, dir=name, progress=round(al / cd, 4) if cd else None,
                                  off=round(of / cd, 4) if cd else None, whip=round(jt / max(tm, 1e-9), 2),
                                  wrist_travel=round(float(np.sum(np.abs(np.diff(Q[:n + 1, 3:], axis=0)))), 4),
                                  unasked=round(un, 5), cmd=round(cd, 5), post_release=round(post, 5),
                                  clamps=r['node'].clamps)), flush=True)
