"""List worst sweep episodes. python3 cands/qp_dik/sweep_worst.py solver.py '{params}' N"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run, scenarios
from kin import ArmKin
solver, params, N = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
kin = ArmKin(); rng = np.random.default_rng(5)
Q0 = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(N)]
def job(i):
    mod = run.load_solver(solver)
    sc = dict(q0=Q0[i], segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params)
    return i, r
if __name__ == '__main__':
    with Pool(8) as p:
        R = p.map(job, range(N))
    np.set_printoptions(precision=2, suppress=True)
    for key in ('off', 'progress'):
        print('worst by', key)
        order = sorted(R, key=lambda t: -t[1][key] if key == 'off' else t[1][key])[:8]
        for i, r in order:
            print(f'  ep{i:3d} prog {r["progress"]:.3f} off {r["off"]:.3f} stuck {r["stuck"]:.2f} smin {r["smin"]:.3f} q0 {Q0[i]} segs ' +
                  ' '.join(f'{s["progress"]:.2f}/{s["off"]:.2f}' if s["progress"] is not None else '-' for s in r['segments']))
