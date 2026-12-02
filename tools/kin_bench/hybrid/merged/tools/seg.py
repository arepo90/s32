"""Per-segment progress/off for a scenario. usage: seg.py solver.py scenario [params_json] [--every N]"""
import sys, os, json
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates
from kin import ArmKin
kin = ArmKin()
import scenarios
hs = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
scs = dict(scenarios.build(kin)); scs.update(hs.build(kin))
m = gates.load(sys.argv[1])
name = sys.argv[2]
p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
sc = scs[name]
Q, C = gates.episode(m, kin, sc['q0'], sc['segs'], p)
k = 0
tot = gates.metrics(kin, Q, C)
print(name, 'TOTAL', {a: round(b, 3) for a, b in tot.items() if b is not None})
for i, s in enumerate(sc['segs']):
    n = int(round(s[0] / gates.DT))
    mm = gates.metrics(kin, Q, C, slice(k, k + n))
    print(f'seg{i} dur={s[0]} v={np.round(s[1],3)} w={np.round(s[2],3)}',
          {a: (round(b, 3) if b is not None else None) for a, b in mm.items()}, 'qend', np.round(Q[k + n], 3))
    k += n
