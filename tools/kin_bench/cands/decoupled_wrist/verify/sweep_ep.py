"""Replay individual seed-77 sweep episodes with several solvers (verifier)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), 'bench'))
import run, scenarios
from kin import ArmKin
kin = ArmKin()
rng = np.random.default_rng(77)
q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(200)]
mods = {n: run.load_solver(p) for n, p in [('cand', 'cands/decoupled_wrist/solver.py'),
        ('dls', 'bench/solvers/dls_baseline.py'), ('pinv', 'bench/solvers/pinv_naive.py')]}
for i in [int(x) for x in sys.argv[1:]]:
    sc = dict(q0=q0s[i], segs=scenarios.random_segs(10_000 + 77 * 1000 + i, 4.0, 1.0))
    print(f'ep {i} q0={np.round(q0s[i], 4)} q3*-q3={2.97289 - q0s[i][2]:+.4f}')
    for s in sc['segs']:
        print('    seg', round(s[0], 2), np.round(s[1], 3), np.round(s[2], 3))
    for n, m in mods.items():
        r = run.run_scenario(m, kin, sc, {})
        print(f'  {n:5s} prog {r["progress"]:.3f} off {r["off"]:.3f} stuck {r["stuck"]:.3f} qdd {r["qdd_pk"]:.0f} vel_viol {r["vel_viol"]} lim {r["lim_viol"]} nan {r["nan"]} segs',
              ' | '.join(f'{s["progress"] if s["progress"] is None else round(s["progress"],2)}/{s["off"] if s["off"] is None else round(s["off"],2)}' for s in r['segments']))
