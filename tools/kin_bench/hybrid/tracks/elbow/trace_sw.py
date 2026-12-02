"""Trace the shoulder_wrist probe (and other named probes) tick by tick."""
import sys, json, os
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
from kin import ArmKin
kin = ArmKin()
path = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else 'sw'
params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
mod = G.load(path)
V, X, Y, Z, O = G.V, G.X, G.Y, G.Z, G.O
if which == 'sw':
    q0 = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0]); segs = [(1.5, V * Y, O), (1.5, -V * Y, O)]
elif which == 'swx':
    q0 = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0]); segs = [(1.5, V * X, O), (1.5, -V * X, O)]
elif which == 'combo':
    q0 = np.array([0.0, -2.3, 2.9727, 0.0, 0.0, 0.0]); segs = [(1.0, -V * X, O), (1.0, V * Z, O), (1.0, O, G.WR * Z), (1.0, O, G.WR * Y)]
elif which.startswith('push'):
    d = float(which[4:]); q0 = G.READY; segs = [(d, V * X, O), (2.0, -V * X, O)]
Q, C = G.episode(mod, kin, q0, segs, params)
print('metrics', G.metrics(kin, Q, C))
n = 0
for dur, v, w in segs:
    m = int(round(dur / G.DT))
    print('seg', v, w, G.metrics(kin, Q, C, slice(n, n + m)))
    n += m
step = int(os.environ.get('EVERY', 10))
for k in range(0, len(Q) - 1, step):
    print(k, np.round(Q[k], 3), 'qd', np.round((Q[k + 1] - Q[k]) / G.DT, 2))
