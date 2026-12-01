"""Re-run the sweep episodes (same seeds as bench/sweep.py) and list the worst ones.
python3 cands/decoupled_wrist/sweepdiag.py [n] [params-json] [solverfile] [--ep i]"""
import sys, os, json
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(R, 'bench'))
from kin import ArmKin
import scenarios, run
args = [a for a in sys.argv[1:] if not a.startswith('--')]
n = int(args[0]) if args else 150
params = json.loads(args[1]) if len(args) > 1 else {}
sf = args[2] if len(args) > 2 else os.path.join(os.path.dirname(__file__), 'solver.py')
mod = run.load_solver(sf); kin = ArmKin(); rng = np.random.default_rng(5)
eps = []
for i in range(n):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    eps.append((i, q0, scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)))
only = [int(a.split('=')[1]) for a in sys.argv if a.startswith('--ep=')]
res = []
for i, q0, segs in eps:
    if only and i not in only:
        continue
    r = run.run_scenario(mod, kin, dict(q0=q0, segs=segs), params)
    res.append((i, r))
np.set_printoptions(precision=2, suppress=True)
key = lambda t: t[1]['progress'] - t[1]['off']
for i, r in sorted(res, key=key)[:15]:
    print(i, f"prog={r['progress']:.2f} off={r['off']:.2f} stuck={r['stuck']:.2f} qdd={r['qdd_pk']:.1f} smin={r['smin']:.3f}", np.array(eps[i][1]),
          ' segs:', ' '.join(f"{s['progress'] if s['progress'] is None else round(s['progress'],2)}/{s['off'] if s['off'] is None else round(s['off'],2)}" for s in r['segments']))
P = np.array([r['progress'] for _, r in res]); O = np.array([r['off'] for _, r in res]); S = np.array([r['stuck'] for _, r in res])
print(f'mean prog {P.mean():.3f} off {O.mean():.3f} stuck {S.mean():.3f}')
