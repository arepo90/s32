import sys, json, os
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import warnings; warnings.filterwarnings('ignore')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
names = sys.argv[3].split(',')
scs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
scs.update(G.scenarios.build(kin))
for n in names:
    r = G.bench_run.run_scenario(mod, kin, scs[n], params)
    print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (list, dict))})
