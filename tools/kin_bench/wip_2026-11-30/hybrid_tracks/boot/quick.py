"""quick.py solver.py 'json-params' -> boot_random, boot_zero, boot_yaw prog/trans, random_holdout, a few visible"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench'); sys.path.insert(0, ROOT + '/holdout'); sys.path.insert(0, ROOT + '/hybrid')
import run, scenarios
import holdout_scenarios as H
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1]); P = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
extra = sys.argv[3].split(',') if len(sys.argv) > 3 else []
hs = H.build(kin); vs = scenarios.build(kin)
out = {}
r = run.run_scenario(mod, kin, hs['random_holdout_boot'], P); out['boot_rand'] = (round(r['progress'], 3), round(r['off'], 3))
r = run.run_scenario(mod, kin, vs['boot_zero'], P); out['boot_zero'] = (round(r['progress'], 3), round(r['off'], 3))
Q, C = G.episode(mod, kin, np.zeros(6), [(2.0, G.O, G.WR * G.Z)], P)
out['yaw'] = (round(G.metrics(kin, Q, C)['progress'], 3), round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3])), 3))
for n in extra:
    sc = hs.get(n) or vs.get(n)
    r = run.run_scenario(mod, kin, sc, P); out[n] = (round(r['progress'], 3), round(r['off'], 3))
print(json.dumps(P), out, flush=True)
