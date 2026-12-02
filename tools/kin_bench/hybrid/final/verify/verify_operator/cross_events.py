"""List q3* crossing events in a node-emulated random session (merged).  python3 cross_events.py <boot|ready> <seed>"""
import sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin(); M = ns.load(ns.MERGED, 'merged'); Q3S = 2.97289
q0 = np.zeros(6) if sys.argv[1] == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
r = ns.drive(M, kin, q0, ns.random_segs(int(sys.argv[2]), 60.0, 1.0))
Q, TGT, MODE = r['Q'], r['TGT'], r['MODE']
qd = np.diff(Q, axis=0) / ns.DT
qdd = np.diff(qd, axis=0) / ns.DT
for k in range(1, len(Q) - 1):
    if (Q[k - 1, 2] - Q3S) * (Q[k, 2] - Q3S) < 0:
        a, b = max(0, k - 30), min(len(qdd), k + 30)
        print(f't={k*ns.DT:6.2f} mode={MODE[k-1]} cmd_world={np.round(TGT[k-1],3).tolist()} q={np.round(Q[k],3).tolist()} '
              f'qd3={qd[k-1,2]:+.3f} |qdd|max(+-0.3s)={np.abs(qdd[a:b]).max():.1f} q3 range(+-0.3s) {Q[a:b+1,2].min():.3f}-{Q[a:b+1,2].max():.3f}')
print('q3 final', round(Q[-1, 2], 3), 'max', round(Q[:, 2].max(), 3))
