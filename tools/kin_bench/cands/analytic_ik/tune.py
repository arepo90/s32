"""Parallel evaluation of param sets on the visible scenarios + the first N sweep episodes.
python3 cands/analytic_ik/tune.py '<json list of param dicts>' [N] [solver]"""
import sys, json, os
sys.path.insert(0, 'bench')
import numpy as np
from multiprocessing import Pool
import run, scenarios
from kin import ArmKin

SOLVER = sys.argv[3] if len(sys.argv) > 3 else 'cands/analytic_ik/solver.py'

def job(args):
    params, kind, key = args
    kin = ArmKin(); mod = run.load_solver(SOLVER)
    if kind == 'sc':
        sc = scenarios.build(kin)[key]
    else:
        rng = np.random.default_rng(5)
        for i in range(key + 1):
            q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
        sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + key, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params)
    return kind, key, {k: r[k] for k in ('progress', 'off', 'stuck', 'drift', 'qdd_pk', 'jerky', 'vel_viol', 'lim_viol', 'nan', 'ms_p99')}

if __name__ == '__main__':
    plist = json.loads(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    names = list(scenarios.build(ArmKin()).keys())
    jobs = [(p, 'sc', n) for p in plist for n in names] + [(p, 'sw', i) for p in plist for i in range(N)]
    with Pool(int(os.environ.get('NP', 8))) as pool:
        res = pool.map(job, jobs)
    k = 0
    for p in plist:
        sc = res[k:k + len(names)]; k += len(names)
        sw = res[k:k + 0]; 
        out = {n: r for (_, n, r) in sc}
        sw = [r for (kind, i, r) in res if kind == 'sw'][plist.index(p) * N:(plist.index(p) + 1) * N]
        P = np.array([r['progress'] for r in sw]); O = np.array([r['off'] for r in sw])
        line = ' '.join(f"{n[:10]}={out[n]['progress']:.2f}/{out[n]['off']:.2f}" for n in names)
        bad = sum(out[n]['vel_viol'] + out[n]['lim_viol'] + out[n]['jerky'] + int(out[n]['nan']) for n in names)
        print(json.dumps(p))
        print('   ', line)
        print(f"    VIS mean prog {np.mean([out[n]['progress'] for n in names]):.3f} off {np.mean([out[n]['off'] for n in names]):.3f} stuck {np.mean([out[n]['stuck'] for n in names]):.3f} bad {bad} drift {max(out[n]['drift'] for n in names):.4f}"
              f" | SWEEP{N} prog {P.mean():.3f} p10 {np.percentile(P,10):.3f} off {O.mean():.3f} p90 {np.percentile(O,90):.3f} stuck {np.mean([r['stuck'] for r in sw]):.3f}"
              f" drift {max(r['drift'] for r in sw):.4f} jerky {sum(r['jerky'] for r in sw)} viol {sum(r['vel_viol']+r['lim_viol'] for r in sw)} ms99 {max(r['ms_p99'] for r in sw):.2f}")
