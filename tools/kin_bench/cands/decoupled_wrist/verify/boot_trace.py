"""Per-segment state of holdout random_holdout_boot for the candidate (verifier)."""
import os, sys
import numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
import importlib.util
kin = ArmKin()
spec = importlib.util.spec_from_file_location('h', 'holdout/holdout_scenarios.py'); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
sc = h.build(kin)['random_holdout_boot']
m = run.load_solver('cands/decoupled_wrist/solver.py')
segs = sc['segs']
q0 = np.array(sc['q0'], float)
for k in [6, 7, 12, 13, 15, 16]:
    sub = dict(q0=q0, segs=segs[:k])
    r = run.run_scenario(m, kin, sub, {}) if k > 0 else None
    qk = np.array(r['q_final'])
    atlim = [j + 1 for j in range(6) if min(qk[j] - kin.lower[j], kin.upper[j] - qk[j]) < 0.01]
    print(f'seg {k}: cmd v={np.round(segs[k][1],3)} w={np.round(segs[k][2],3)} q_start={qk} joints within 0.01 of limit: {atlim}')
