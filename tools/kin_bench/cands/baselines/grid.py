"""Parallel grid: python3 cands/baselines/grid.py <solver> '<json list of params>' [nsweep]
One line per param set: per-scenario P/off, sweep aggregates, score (same as tune.py)."""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'bench')
from kin import ArmKin
import run, scenarios
kin = ArmKin(); SCS = scenarios.build(kin)
SOLVER = sys.argv[1]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 40

def score(r):
    return (min(r['progress'], 1.0) - 1.5 * r['off'] - 0.5 * r['stuck'] - 0.01 * r['jerky']
            - 1.0 * (r['vel_viol'] > 0) - 5 * (r['lim_viol'] > 0) - 5 * r['nan'])

def job(args):
    pi, params, kind, key = args
    mod = run.load_solver(SOLVER)
    if kind == 'sc':
        sc = SCS[key]
    else:
        rng = np.random.default_rng(5); q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(key + 1)]
        sc = dict(q0=q0s[key], segs=scenarios.random_segs(10_000 + 5 * 1000 + key, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params)
    r.pop('segments'); return pi, kind, key, r

if __name__ == '__main__':
    plist = json.loads(sys.argv[2])
    jobs = [(i, p, 'sc', n) for i, p in enumerate(plist) for n in SCS] + \
           [(i, p, 'sw', k) for i, p in enumerate(plist) for k in range(NS)]
    out = {}
    with Pool(15) as pool:
        for pi, kind, key, r in pool.imap_unordered(job, jobs):
            out.setdefault(pi, {}).setdefault(kind, {})[key] = r
    for i, p in enumerate(plist):
        sc, sw = out[i]['sc'], list(out[i].get('sw', {}).values())
        ssc = np.mean([score(r) for r in sc.values()]); ssw = np.mean([score(r) for r in sw]) if sw else 0
        line = ' '.join(f'{n[:8]}={sc[n]["progress"]:.2f}/{sc[n]["off"]:.2f}' for n in SCS)
        bad = sum(r['vel_viol'] > 0 for r in sc.values()), sum(r['jerky'] for r in sc.values())
        print(f'{json.dumps(p)}\n   {line}\n   vv/jk={bad} SW P={np.mean([e["progress"] for e in sw]):.3f} off={np.mean([e["off"] for e in sw]):.3f} '
              f'st={np.mean([e["stuck"] for e in sw]):.3f} vv={sum(e["vel_viol"]>0 for e in sw)} jk={sum(e["jerky"] for e in sw)} '
              f'SCORE sc={ssc:.4f} sw={ssw:.4f} tot={ssc+ssw:.4f}', flush=True)
