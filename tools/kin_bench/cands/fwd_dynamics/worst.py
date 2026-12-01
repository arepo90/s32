"""List worst sweep episodes. python3 worst.py solver.py '{params}' [N]"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import scenarios, run
kin = ArmKin(); prm = json.loads(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 60
rng = np.random.default_rng(5); SW = []
for i in range(N):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    SW.append(dict(q0=q0, segs=scenarios.random_segs(10_000 + 5000 + i, 4.0, 1.0)))
def job(i):
    r = run.run_scenario(run.load_solver(sys.argv[1]), kin, SW[i], prm); return i, r
with Pool(16) as p: out = p.map(job, range(N))
out.sort(key=lambda t: -(t[1]['off'] + (1 - t[1]['progress'])))
for i, r in out[:12]:
    print(i, f"p{r['progress']:.2f} o{r['off']:.2f} st{r['stuck']:.2f} smin{r['smin']:.3f}", 'q0', np.round(SW[i]['q0'], 2), 'segs', ' '.join(f"{s['progress'] if s['progress'] is None else round(s['progress'],2)}/{s['off'] if s['off'] is None else round(s['off'],2)}" for s in r['segments']))
