"""Per-episode sweep comparison of two param sets. python3 cmp_eps.py solver '{A}' '{B}' N"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run, scenarios
from kin import ArmKin
solver, PA, PB, N = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), int(sys.argv[4])
kin = ArmKin(); rng = np.random.default_rng(5)
Q0 = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(N)]
def job(a):
    i, p = a
    mod = run.load_solver(solver)
    sc = dict(q0=Q0[i], segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
    return run.run_scenario(mod, kin, sc, p)
if __name__ == '__main__':
    with Pool(12) as pool:
        R = pool.map(job, [(i, PA) for i in range(N)] + [(i, PB) for i in range(N)])
    A, B = R[:N], R[N:]
    d = sorted(range(N), key=lambda i: (B[i]['progress'] - B[i]['off']) - (A[i]['progress'] - A[i]['off']))
    np.set_printoptions(precision=2, suppress=True)
    for i in d[:6] + d[-4:]:
        print(f'ep{i:3d} A {A[i]["progress"]:.3f}/{A[i]["off"]:.3f} B {B[i]["progress"]:.3f}/{B[i]["off"]:.3f} q0 {Q0[i]}')
