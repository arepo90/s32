import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load(sys.argv[1] if len(sys.argv) > 1 else 'solver.py')
q3s = 2.97289
for name, q0, v, w in (('w0 +rx', [0.0, -1.0, q3s, 0, 0, 0], G.O, G.WR * G.X), ('stp -z', [0.3, -1.2, q3s + 0.01, 0.2, 0.5, 0.1], -G.V * G.Z, G.O),
                       ('w0 -z', [0.0, -1.0, q3s, 0, 0, 0], -G.V * G.Z, G.O), ('st -z', [0.3, -1.2, q3s, 0.2, 0.5, 0.1], -G.V * G.Z, G.O)):
    row = []
    for p in ({}, {'elbow_probe': False}, {'elbow_recentre': False}, {'elbow_probe': False, 'elbow_recentre': False}, {'sh_escape': False}):
        Q, C = G.episode(mod, kin, np.array(q0), [(1.5, v, w)], p)
        s = mod.make_solver(kin, 0.01, **p); s.reset(np.array(q0))
        row.append('%.2f(q3end %.3f)' % (G.metrics(kin, Q, C)['progress'], Q[-1][2]))
    print(name, ' | '.join(row))
