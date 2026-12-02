"""longest freeze per variant for one session seed. python3 sess_fr.py <boot|ready> seed '[{..}]'"""
import json, sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin(); M = ns.load(ns.MERGED, 'final')
q0 = np.zeros(6) if sys.argv[1] == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
for p in json.loads(sys.argv[3]):
    r = ns.drive(M, kin, q0, ns.random_segs(int(sys.argv[2]), 60.0, 1.0), p)
    m = ns.analyse(kin, r)
    print(json.dumps(p), 'prog %.3f stuck %.3f freeze_max %.2f n>1s %d' % (m['progress'], m['stuck'], m['freeze_max_s'], m['freezes_gt1s']), flush=True)
