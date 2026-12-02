"""Search short two-segment stick sequences from READY for J-acceleration steps (> 30 rad/s^2), merged vs elbow_cross off.
python3 jerk_search.py"""
import itertools, sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin(); M = ns.load(ns.MERGED, 'merged'); B = ns.load(ns.BASE, 'base')
READY = np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
dirs = {'x': [1, 0, 0], 'x-z': [0.7, 0, -0.7], 'x+z': [0.7, 0, 0.7], 'z': [0, 0, 1], '-z': [0, 0, -1], 'x+y': [0.7, 0.7, 0], 'y': [0, 1, 0]}
O = np.zeros(3)
def peak(mod, segs, p):
    Q = ns.drive(mod, kin, READY, segs, p)['Q']
    qd = np.diff(Q, axis=0) / ns.DT
    qdd = np.abs(np.diff(qd, axis=0)) / ns.DT
    return qdd.max(), int((qdd.max(axis=1) > 30).sum())
for (n1, d1), (n2, d2) in itertools.product(dirs.items(), repeat=2):
    for t1 in (2.0, 3.0):
        segs = [(t1, ns.V * np.array(d1, float), O), (3.0, ns.V * np.array(d2, float), O)]
        m = peak(M, segs, {})
        if m[0] > 25:
            print(n1, t1, '->', n2, 'merged qdd %.1f (%d ticks)' % m, '| elbow_cross off %.1f' % peak(M, segs, {'elbow_cross': False})[0],
                  '| base %.1f' % peak(B, segs, {})[0], flush=True)
print('done')
