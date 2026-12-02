"""Elbow branch flips in random sessions: crossings of q3* and time on the far branch (q3 > q3* + 0.05).
  python3 farbranch.py <boot|ready> <seed0> <n> [dur]   -> merged, merged elbow_cross=False, base"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

q0n, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dur = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
kin = ns.ArmKin()
M = ns.load(ns.MERGED, 'merged')
B = ns.load(ns.BASE, 'base')
Q3S = 2.97289
q0 = np.zeros(6) if q0n == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
for seed in range(s0, s0 + n):
    segs = ns.random_segs(seed, dur, 1.0)
    out = dict(seed=seed)
    for tag, mod, p in (('m', M, {}), ('m_noX', M, {'elbow_cross': False}), ('b', B, {})):
        r = ns.drive(mod, kin, q0, segs, p)
        q3 = r['Q'][:, 2]
        side = np.sign(q3 - Q3S)
        nz = side[side != 0]
        cross = int(np.sum(nz[1:] != nz[:-1]))
        m = ns.analyse(kin, r)
        out[tag] = dict(cross=cross, far_s=round(float(np.sum(q3 > Q3S + 0.05)) * ns.DT, 2),
                        q3max=round(float(q3.max()), 3), prog=round(m['progress'], 3), stuck=round(m['stuck'], 3))
    print(json.dumps(out), flush=True)
