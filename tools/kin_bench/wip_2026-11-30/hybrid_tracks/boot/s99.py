"""s99.py solver.py base-json 'key=v1,v2,..;key2=...' -> seed-99 boot progress for one-at-a-time perturbations"""
import json, sys
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench')
import run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1]); B = json.loads(sys.argv[2])
sc = dict(q0=[0.0] * 6, segs=scenarios.random_segs(99, 30.0, 1.0))
PL = [dict(B)]
for item in sys.argv[3].split(';') if len(sys.argv) > 3 else []:
    k, vs = item.split('=')
    for v in vs.split(','):
        P = dict(B); P[k] = float(v); PL.append(P)
for P in PL:
    r = run.run_scenario(mod, kin, sc, P)
    print('s99 %.3f/%.3f %s' % (r['progress'], r['off'], json.dumps(P)), flush=True)
