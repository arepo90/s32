"""node-emulated 60 s random sessions, variant ablation.  python3 sess_ab.py <boot|ready> seed0 n '[{..}]' [scale]"""
import json, sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin(); M = ns.load(ns.MERGED, 'final')
q0 = np.zeros(6) if sys.argv[1] == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
s0, n = int(sys.argv[2]), int(sys.argv[3]); V = json.loads(sys.argv[4]); sc = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
for p in V:
    P, S, F = [], [], []
    for seed in range(s0, s0 + n):
        r = ns.drive(M, kin, q0, ns.random_segs(seed, 60.0, sc), p)
        m = ns.analyse(kin, r)
        P.append(m['progress']); S.append(m['stuck']); F.append(m['freezes_gt1s'])
    print(json.dumps(p), 'prog %.4f stuck %.4f fr1s %.2f' % (np.mean(P), np.mean(S), np.mean(F)), 'per-seed', [round(x, 3) for x in P], flush=True)
