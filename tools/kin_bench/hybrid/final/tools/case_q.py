import json, sys
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench'); sys.path.insert(0, SP + '/hybrid')
import numpy as np
from kin import ArmKin
import gates
k = ArmKin(); db = json.load(open(SP + '/trap/cases.json')); CF, CS = db['configs'], {c['id']: c for c in db['cases']}
mod = gates.load(SP + '/hybrid/final/solver.py')
c = CS[int(sys.argv[1])]; q0 = np.array(CF[c['cfg']]['q0']); v, w = np.array(c['v_world']), np.array(c['w_world'])
print('q0', np.round(q0, 3), c['cmd'])
for p in json.loads(sys.argv[2]):
    Q, C = gates.episode(mod, k, q0, [(1.0, v, w)], p)
    print(json.dumps(p), 'prog %.3f' % gates.metrics(k, Q, C)['progress'], 'q3 at 0.25/0.5/1.0', np.round(Q[[25, 50, 100], 2], 4), 'q_end', np.round(Q[-1], 2))
