"""corner.py solver.py 'p1;p2' [n] -> random 8 s stick from random corner starts (J2/J3 on stowed limits)"""
import json, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench')
import run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
PL = [json.loads(x) for x in sys.argv[2].split(';')] if len(sys.argv) > 2 else [{}]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
rng = np.random.default_rng(4242)
cases = []
for i in range(n):
    q0 = [rng.uniform(-1.2, 1.2), -rng.uniform(0, 0.05), rng.uniform(0, 0.05),
          rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)]
    if i % 4 == 0:
        q0 = [0.0] * 6
    cases.append(dict(q0=q0, segs=scenarios.random_segs(500 + i, 8.0, 1.0)))
for P in PL:
    pr, of, st = [], [], []
    for sc in cases:
        r = run.run_scenario(mod, kin, sc, P)
        assert r['lim_viol'] == 0 and r['vel_viol'] == 0 and not r['nan']
        if r['progress'] == 0 and r['off'] == 0:
            continue
        pr.append(r['progress']); of.append(r['off']); st.append(r['stuck'])
    print('corner %.3f/%.3f/%.3f p10 %.2f %s' % (np.mean(pr), np.mean(of), np.mean(st), np.percentile(pr, 10), json.dumps(P)), flush=True)
