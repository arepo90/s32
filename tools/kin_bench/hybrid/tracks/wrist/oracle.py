"""MEASUREMENT ONLY (not a design): upper bound of slow_fine for a whip-safe controller that is allowed
to reconfigure only after the first 1.5 s (= after the fine-probe window). Forces the swing ramp to 1
from tick T on by pinning the sustained-demand accumulator."""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates, scenarios, run as bench_run
kin = gates.ArmKin(); mod = gates.load(sys.argv[1]); T = int(sys.argv[2])
alt = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
sc = alt.build(kin)['slow_fine']
orig = mod.make_solver
def mk(kin, dt, **p):
    s = orig(kin, dt, **p); s._k = 0; f = s.step
    def step(q, tw):
        if s._k >= T: s.sw_acc = 10.0
        s._k += 1; return f(q, tw)
    s.step = step; return s
mod.make_solver = mk
P = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
Q, C = gates.episode(mod, kin, sc["q0"], sc["segs"], P)
seg = [gates.metrics(kin, Q, C, slice(150 * i, 150 * i + 150)) for i in range(4)]
r = bench_run.run_scenario(mod, kin, sc, P)
print(T, f"slow_fine {r['progress']:.3f} segs " + ' '.join(f"{m['progress']:.2f}/w{m['whip']:.0f}" for m in seg))
