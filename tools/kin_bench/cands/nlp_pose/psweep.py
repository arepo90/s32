"""Parallel re-implementation of bench/sweep.py (same seeds/episodes) for fast tuning.
usage: psweep.py solver.py '{params}' [n] [workers]"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import warnings; warnings.filterwarnings('ignore')
from kin import ArmKin
import run, scenarios

def ep(args):
    path, params, i, q0 = args
    kin = ArmKin(); mod = run.load_solver(path)
    sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params); r['i'] = i; r['q0'] = list(map(float, q0))
    return r

if __name__ == '__main__':
    path = sys.argv[1]; params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    kin = ArmKin(); rng = np.random.default_rng(5)
    jobs = [(path, params, i, rng.uniform(kin.lower + 0.05, kin.upper - 0.05)) for i in range(n)]
    with Pool(nw) as pool:
        eps = pool.map(ep, jobs, chunksize=1)
    P = np.array([e['progress'] for e in eps]); Of = np.array([e['off'] for e in eps])
    agg = dict(nan=int(sum(e['nan'] for e in eps)), lim=int(sum(e['lim_viol'] > 0 for e in eps)),
               vel=int(sum(e['vel_viol'] > 0 for e in eps)), prog=round(float(P.mean()), 4),
               p10=round(float(np.percentile(P, 10)), 4), pmin=round(float(P.min()), 4),
               off=round(float(Of.mean()), 4), off90=round(float(np.percentile(Of, 90)), 4), offmax=round(float(Of.max()), 3),
               stuck=round(float(np.mean([e['stuck'] for e in eps])), 4), drift=round(float(max(e['drift'] for e in eps)), 5),
               qdd90=round(float(np.percentile([e['qdd_pk'] for e in eps], 90)), 2), jerky=int(sum(e['jerky'] for e in eps)))
    print(json.dumps(agg))
    if len(sys.argv) > 5:
        json.dump(eps, open(sys.argv[5], 'w'))
