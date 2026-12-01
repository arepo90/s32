"""Run selected trapfind case ids through one or more solvers. usage: ids.py id,id,... solver.py [solver2.py ...] [--params JSON]"""
import json, sys
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
from kin import ArmKin
import run as benchrun
args = sys.argv[1:]
params = {}
if '--params' in args:
    i = args.index('--params'); params = json.loads(args[i + 1]); del args[i:i + 2]
ids = [int(x) for x in args[0].split(',')]
db = json.load(open(S + '/trap/cases.json'))
kin = ArmKin()
mods = [benchrun.load_solver(p) for p in args[1:]]
for cid in ids:
    c = db['cases'][cid]; q0 = db['configs'][c['cfg']]['q0']
    v, w = np.array(c['v_world']), np.array(c['w_world'])
    out = []
    for m in mods:
        r = benchrun.run_scenario(m, kin, dict(q0=q0, segs=[(0.3, v, w), (0.7, v, w)]), params)
        out.append(f"{r['progress']:+.2f}/{r['off']:.2f} (e{r['segments'][0]['progress']:+.2f})")
    print(cid, c['cat'], c['cmd'], c['label_strict'][:10], ' | '.join(out))
