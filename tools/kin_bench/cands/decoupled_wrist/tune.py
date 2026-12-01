"""Evaluate param sets on all visible scenarios + first N sweep episodes (parallel).
python3 cands/decoupled_wrist/tune.py N '[{...},{...}]' [solverfile]"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(R, 'bench'))
from kin import ArmKin
import scenarios, run
N = int(sys.argv[1]); PS = json.loads(sys.argv[2])
SF = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), 'solver.py')

def job(args):
    pi, name = args
    kin = ArmKin(); mod = run.load_solver(SF)
    if name.startswith('sw'):
        i = int(name[2:]); rng = np.random.default_rng(5)
        for _ in range(i + 1):
            q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
        sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
    else:
        sc = scenarios.build(kin)[name]
    r = run.run_scenario(mod, kin, sc, PS[pi])
    return pi, name, r

if __name__ == '__main__':
    names = list(scenarios.build(ArmKin()).keys())
    jobs = [(pi, n) for pi in range(len(PS)) for n in names + [f'sw{i}' for i in range(N)]]
    with Pool(int(os.environ.get("NPROC", "12"))) as pool:
        out = pool.map(job, jobs, chunksize=1)
    for pi, p in enumerate(PS):
        rs = {n: r for (qi, n, r) in out if qi == pi}
        sw = [r for n, r in rs.items() if n.startswith('sw')]
        line = ' '.join(f"{n[:10]}={rs[n]['progress']:.2f}/{rs[n]['off']:.2f}" for n in names)
        bad = sum(r['vel_viol'] > 0 or r['lim_viol'] > 0 or r['nan'] for r in rs.values())
        jerk = sum(r['jerky'] for r in rs.values())
        print(json.dumps(p))
        print('  ', line)
        if sw:
            P = np.array([r['progress'] for r in sw]); O = np.array([r['off'] for r in sw])
            print(f"   SWEEP{N}: prog {P.mean():.3f} p10 {np.percentile(P,10):.3f} off {O.mean():.3f} p90 {np.percentile(O,90):.3f} max {O.max():.2f} stuck {np.mean([r['stuck'] for r in sw]):.3f} qdd90 {np.percentile([r['qdd_pk'] for r in sw],90):.1f} bad={bad} jerky={jerk} ms99={max(r['ms_p99'] or 0 for r in rs.values()):.2f}")
