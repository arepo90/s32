"""per-segment progress on random_holdout_boot for merged vs final variants. python3 seg99.py '[{..}]'"""
import importlib.util, json, sys
import numpy as np
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench'); sys.path.insert(0, SP + '/hybrid')
from kin import ArmKin
import gates
def load(p, n):
    sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
k = ArmKin()
H = load(SP + '/holdout/holdout_scenarios.py', 'h').build(k)['random_holdout_boot']
segs = [(d, np.asarray(v, float), np.asarray(w, float)) for d, v, w in H['segs']]
runs = [('merged', load(SP + '/hybrid/merged/solver.py', 'm'), {})] + [('final' + json.dumps(p), load(SP + '/hybrid/final/solver.py', 'f'), p) for p in json.loads(sys.argv[1])]
for tag, mod, p in runs:
    Q, C = gates.episode(mod, k, np.zeros(6), segs, p)
    n0 = 0; row = []
    for d, v, w in segs:
        n = int(round(d / 0.01)); m = gates.metrics(k, Q, C, slice(n0, n0 + n)); n0 += n
        row.append('%5.2f' % m['progress'] if m['progress'] is not None else '  -  ')
    print('%-40s' % tag[:40], gates.metrics(k, Q, C)['progress'].__round__(3), ' '.join(row))
