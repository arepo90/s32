"""Locate |qdd| > 30 rad/s^2 ticks in a node-emulated random session.  python3 jerk_find.py <boot|ready> <seed> [params]"""
import json, sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin(); M = ns.load(ns.MERGED, 'merged')
p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
q0 = np.zeros(6) if sys.argv[1] == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
r = ns.drive(M, kin, q0, ns.random_segs(int(sys.argv[2]), 60.0, 1.0), p)
Q, TGT, MODE = r['Q'], r['TGT'], r['MODE']
qd = np.diff(Q, axis=0) / ns.DT
qdd = np.diff(qd, axis=0) / ns.DT
for k in np.where(np.max(np.abs(qdd), axis=1) > 30)[0]:
    j = int(np.argmax(np.abs(qdd[k])))
    print(f't={(k+1)*ns.DT:.2f} joint J{j+1} qdd={qdd[k,j]:.1f} qd {np.round(qd[k-2:k+3,j],3).tolist()} q={np.round(Q[k+1],3).tolist()} mode={MODE[k]}->{MODE[k+1]} cmd={np.round(TGT[k],3).tolist()}')
print('max qdd', np.abs(qdd).max())
