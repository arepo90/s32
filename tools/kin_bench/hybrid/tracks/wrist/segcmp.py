"""Per-segment progress of one scenario for several (solver, params) configs.
usage: segcmp.py scenario solverA 'paramsA' [solverB 'paramsB' ...]"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates, scenarios, run as bench_run
kin = gates.ArmKin()
alt = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
scs = dict(scenarios.build(kin)); scs.update(alt.build(kin)); sc = scs[sys.argv[1]]
res = []
for i in range(2, len(sys.argv), 2):
    mod = gates.load(sys.argv[i]); r = bench_run.run_scenario(mod, kin, sc, json.loads(sys.argv[i + 1]))
    res.append(r); print(sys.argv[i], sys.argv[i + 1], f"prog {r['progress']:.4f} off {r['off']:.4f}")
for k, segs in enumerate(zip(*[r['segments'] for r in res])):
    ps = [s['progress'] for s in segs]
    if any(p is None for p in ps): continue
    d = max(ps) - min(ps)
    if d > 0.02:
        print(f"seg {k:3d} t={sum(s[0] for s in sc['segs'][:k]):5.1f} " + ' '.join(f"{p:+.3f}" for p in ps), np.round(sc['segs'][k][1], 3), np.round(sc['segs'][k][2], 3))
