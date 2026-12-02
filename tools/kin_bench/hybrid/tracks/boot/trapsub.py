"""trapsub.py solver.py 'p1;p2' -> trapfind cases whose config lies in the corner band (J2>-0.5 or J3<0.5),
labels FEASIBLE_1ST/RECONFIG_NEAR: #traps (prog<0.15), mean progress/off, and trap ids."""
import json, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench')
import run
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
C = json.load(open(ROOT + '/trap/cases.json')); cf = C['configs']
band = {c['i'] for c in cf if c['q0'][1] > -0.5 or c['q0'][2] < 0.5}
cases = [c for c in C['cases'] if c['cfg'] in band and c['label'] in ('FEASIBLE_1ST', 'RECONFIG_NEAR')]
PL = [json.loads(x) for x in sys.argv[2].split(';')] if len(sys.argv) > 2 else [{}]
for P in PL:
    pr, of, tr = [], [], []
    for c in cases:
        v, w = np.array(c['v_world']), np.array(c['w_world'])
        r = run.run_scenario(mod, kin, dict(q0=cf[c['cfg']]['q0'], segs=[(0.3, v, w), (0.7, v, w)]), P)
        pr.append(r['progress']); of.append(r['off'])
        if r['progress'] < 0.15:
            tr.append(c['id'])
    print('band n=%d prog %.4f off %.4f traps %d %s %s' % (len(cases), np.mean(pr), np.mean(of), len(tr), json.dumps(P), tr), flush=True)
