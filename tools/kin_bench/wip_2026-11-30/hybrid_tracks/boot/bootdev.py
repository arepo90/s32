"""bootdev.py solver.py 'p1;p2;...' [seeds] -> seed-99 and dev-seed random-stick-from-q=0 progress/off"""
import json, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench')
import run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
PL = [json.loads(x) for x in sys.argv[2].split(';')] if len(sys.argv) > 2 else [{}]
seeds = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 2, 3, 4, 5, 6, 7, 8]
for P in PL:
    res = {}
    for sd in [99] + seeds:
        sc = dict(q0=[0.0] * 6, segs=scenarios.random_segs(sd, 30.0, 1.0))
        r = run.run_scenario(mod, kin, sc, P)
        assert r['lim_viol'] == 0 and r['vel_viol'] == 0 and not r['nan'], (sd, r['lim_viol'], r['vel_viol'])
        res[sd] = (r['progress'], r['off'], r['stuck'])
    d = np.array([res[s] for s in seeds])
    print('s99 %.3f/%.3f dev %.3f/%.3f/%.3f %s | %s' % (res[99][0], res[99][1], *d.mean(0), json.dumps(P),
          ' '.join('%.2f' % x for x in d[:, 0])), flush=True)
