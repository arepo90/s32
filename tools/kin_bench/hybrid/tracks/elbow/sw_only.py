import sys, json, os
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import warnings; warnings.filterwarnings('ignore')
import gates as G
from kin import ArmKin
kin = ArmKin()
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
mod = G.load(sys.argv[1])
V, X, Y, Z, O = G.V, G.X, G.Y, G.Z, G.O
qs = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0])
for nm, segs in (('sw', [(1.5, V * Y, O), (1.5, -V * Y, O)]), ('sw-', [(1.5, -V * Y, O), (1.5, V * Y, O)])):
    Q, C = G.episode(mod, kin, qs, segs, params)
    m = G.metrics(kin, Q, C); m1 = G.metrics(kin, Q, C, slice(0, 150)); m2 = G.metrics(kin, Q, C, slice(150, 300))
    print(nm, 'prog %.3f off %.3f whip %.1f | seg1 %.3f/%.3f seg2 %.3f/%.3f viol %d' % (m['progress'], m['off'], m['whip'], m1['progress'], m1['off'], m2['progress'], m2['off'], G.violations(kin, Q)), 'qend', np.round(Q[-1], 2))
