"""Quick probes: boot_yaw, shoulder_wrist, push sweep, combo. usage: probe_misc.py solver.py '{params}' [names]"""
import sys, json, os
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import warnings; warnings.filterwarnings('ignore')
import gates as G
from kin import ArmKin
kin = ArmKin()
mod = G.load(sys.argv[1])
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
names = sys.argv[3].split(',') if len(sys.argv) > 3 else ['boot_yaw', 'sw', 'push']
V, X, Y, Z, O, WR = G.V, G.X, G.Y, G.Z, G.O, G.WR
for nm in names:
    if nm == 'boot_yaw':
        Q, C = G.episode(mod, kin, np.zeros(6), [(2.0, O, WR * Z)], params)
        print(nm, 'trans %.4f' % np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3]), G.metrics(kin, Q, C), np.round(Q[-1], 2))
    elif nm == 'sw':
        qs = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0])
        Q, C = G.episode(mod, kin, qs, [(1.5, V * Y, O), (1.5, -V * Y, O)], params)
        print(nm, G.metrics(kin, Q, C), np.round(Q[-1], 2))
    elif nm == 'push':
        r = []
        for d in (2, 5, 8, 12):
            Q, C = G.episode(mod, kin, G.READY, [(d, V * X, O), (2.0, -V * X, O)], params)
            n0 = int(d / G.DT)
            r.append(round(G.metrics(kin, Q, C, slice(n0, n0 + 200))['progress'], 3))
            r.append(round(float(Q[:, 2].max()), 4))
        print(nm, r)
