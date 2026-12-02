"""run trap case ids with param variants (same runner as trapfind). python3 trapsub.py ids.json|1,2,3 '[{..}]'"""
import json, os, sys
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench'); sys.path.insert(0, SP + '/hybrid')
import numpy as np
from kin import ArmKin
import run as br
import gates
k = ArmKin()
db = json.load(open(SP + '/trap/cases.json')); CF, CS = db['configs'], {c['id']: c for c in db['cases']}
ids = json.load(open(sys.argv[1])) if sys.argv[1].endswith('.json') else [int(x) for x in sys.argv[1].split(',')]
mod = gates.load(sys.argv[3] if len(sys.argv) > 3 else SP + '/hybrid/final/solver.py')
for p in json.loads(sys.argv[2]):
    P = []
    for i in ids:
        c = CS[i]; q0 = np.array(CF[c['cfg']]['q0']); v, w = np.array(c['v_world']), np.array(c['w_world'])
        x = br.run_scenario(mod, k, dict(q0=q0, segs=[(0.3, v, w), (0.7, v, w)]), p)
        P.append(x['progress'])
    print(json.dumps(p), 'mean %.3f traps(<.15) %d' % (np.mean(P), sum(x < 0.15 for x in P)), [round(x, 2) for x in P], flush=True)
