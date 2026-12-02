"""Boot-unfold leak outside the stowed corner: poses with ONLY J2 near its upper limit (q2 > -0.5) or ONLY
J3 near its lower limit (q3 < 0.5), random elsewhere; fine stick 3/10/30 % in 12 directions, 1.5 s.
Compare merged vs merged boot_unfold=False: unasked translation (rotation cmds) / rotation (translation cmds),
progress.   python3 boot_leak.py <seed> <nposes>"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

seed, npose = int(sys.argv[1]), int(sys.argv[2])
kin = ns.ArmKin()
mod = ns.load(ns.MERGED, 'merged')
rng = np.random.default_rng(seed)
lo, hi = kin.lower + 0.1, kin.upper - 0.1
DIRS = []
for ax in range(3):
    for sg in (1, -1):
        e = np.zeros(3)
        e[ax] = sg
        DIRS.append(('v' + 'xyz'[ax] + '+-'[sg < 0], e, np.zeros(3)))
        DIRS.append(('w' + 'xyz'[ax] + '+-'[sg < 0], np.zeros(3), e))
for pi in range(npose):
    q0 = rng.uniform(lo, hi)
    kind = 'j2' if pi % 2 == 0 else 'j3'
    if kind == 'j2':
        q0[1] = rng.uniform(-0.5, -0.02)
        q0[2] = rng.uniform(0.9, 3.3)
    else:
        q0[2] = rng.uniform(0.02, 0.5)
        q0[1] = rng.uniform(-3.0, -0.9)
    for s in (0.03, 0.10, 0.30):
        for name, ev, ew in DIRS:
            res = {}
            for tag, p in (('m', {}), ('nb', {'boot_unfold': False})):
                r = ns.drive(mod, kin, q0, [(1.5, s * ns.V * ev, s * ns.WR * ew)], p)
                Q, TW = r['Q'], r['TW']
                cd = al = 0.0
                for k in range(150):
                    x = ns.WT * ns.tool_delta(kin, Q[k], Q[k + 1])
                    wc = ns.WT * TW[k] * ns.DT
                    nc = np.linalg.norm(wc)
                    if nc > 1e-7:
                        cd += nc
                        al += float(x @ wc) / nc
                Tq0, Tq1 = kin.fk(Q[0]), kin.fk(Q[-1])
                dp = float(np.linalg.norm(Tq1[:3, 3] - Tq0[:3, 3]))
                dr = float(np.linalg.norm(ns.rot_log(Tq1[:3, :3] @ Tq0[:3, :3].T)))
                res[tag] = dict(prog=round(al / cd, 3), dp=round(dp, 4), dr=round(dr, 4),
                                dq23=round(float(np.abs(Q[-1][1:3] - Q[0][1:3]).sum()), 3))
            print(json.dumps(dict(pose=pi, kind=kind, q0=[round(float(v), 3) for v in q0], s=s, dir=name, **res)),
                  flush=True)
