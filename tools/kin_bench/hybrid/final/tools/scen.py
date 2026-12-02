"""Run named visible/holdout scenarios on final (or given) solver with param variants.
   python3 scen.py <scen1,scen2> '<json list of param dicts>' [solver]"""
import importlib.util, json, os, sys
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench')
from kin import ArmKin
import run as br
import scenarios


def load(p, n):
    sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


k = ArmKin()
names = sys.argv[1].split(',')
variants = json.loads(sys.argv[2])
path = sys.argv[3] if len(sys.argv) > 3 else SP + '/hybrid/final/solver.py'
mod = load(path, 'x')
allsc = dict(scenarios.build(k))
allsc.update(load(SP + '/holdout/holdout_scenarios.py', 'h').build(k))
for p in variants:
    out = {}
    for n in names:
        r = br.run_scenario(mod, k, allsc[n], p)
        out[n] = (round(r['progress'], 3), round(r['off'], 3), round(r['stuck'], 3))
    print(json.dumps(p), out, flush=True)
