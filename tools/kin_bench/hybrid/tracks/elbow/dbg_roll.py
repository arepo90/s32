import sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load('solver.py')
exec(open('force_side.py').read().split('class Wrap')[0].split('mod = G.load')[1].split('\n', 1)[1])
p = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
for n, (q0, v) in cases.items():
    s = mod.make_solver(kin, 0.01, **p); q = np.array(q0, float)
    vb = np.concatenate([kin.R_world_base.T @ v, np.zeros(3)])
    print(n, ['%.3f' % s._sh_rollout(q, vb * a, sd) for a in (0.1, 1.0) for sd in (1.0, -1.0)])
