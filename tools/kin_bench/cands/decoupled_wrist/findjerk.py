import sys, os, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'bench')
from kin import ArmKin
import scenarios, run
P = json.loads(sys.argv[2]); N = int(sys.argv[1])
def job(i):
    kin = ArmKin(); mod = run.load_solver('cands/decoupled_wrist/solver.py'); rng = np.random.default_rng(5)
    for _ in range(i + 1):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    r = run.run_scenario(mod, kin, dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)), P)
    return i, r['jerky'], r['qdd_pk'], r['vel_viol'], r['lim_viol']
with Pool(12) as p:
    for i, j, qdd, vv, lv in p.map(job, range(N)):
        if j or vv or lv:
            print(i, j, qdd, vv, lv)
