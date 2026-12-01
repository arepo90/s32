"""Compact multi-config evaluation. python3 tune.py solver.py '[{params},...]' [--sweep N] [--only a,b]"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import scenarios, run

ap = argparse.ArgumentParser(); ap.add_argument('solver'); ap.add_argument('configs')
ap.add_argument('--sweep', type=int, default=60); ap.add_argument('--only', default='')
ap.add_argument('--seed', type=int, default=5)
a = ap.parse_args()
kin = ArmKin()
SC = scenarios.build(kin)
names = [n for n in SC if not a.only or n in a.only.split(',')]
rng = np.random.default_rng(a.seed)
SW = []
for i in range(a.sweep):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    SW.append(dict(q0=q0, segs=scenarios.random_segs(10_000 + a.seed * 1000 + i, 4.0, 1.0)))

def job(args):
    ci, kind, key, prm = args
    mod = run.load_solver(a.solver)
    sc = SC[key] if kind == 's' else SW[key]
    r = run.run_scenario(mod, kin, sc, prm)
    r.pop('segments', None)
    return ci, kind, key, r

cfgs = json.loads(a.configs)
jobs = [(ci, 's', n, p) for ci, p in enumerate(cfgs) for n in names] + \
       [(ci, 'w', i, p) for ci, p in enumerate(cfgs) for i in range(len(SW))]
with Pool(os.cpu_count()) as pool:
    out = pool.map(job, jobs, chunksize=1)
for ci, p in enumerate(cfgs):
    print('=== cfg', ci, json.dumps(p))
    S = {k: r for c, kd, k, r in out if c == ci and kd == 's'}
    line = ''
    for n in names:
        r = S[n]
        line += f'  {n[:14]:14s} p{r["progress"]:.3f} o{r["off"]:.3f} s{r["stuck"]:.3f} d{r["drift"]:.3f} j{r["jerky"]} L{r["lim_viol"]} V{r["vel_viol"]}{" NAN" if r["nan"] else ""}\n'
    print(line, end='')
    W = [r for c, kd, k, r in out if c == ci and kd == 'w']
    if W:
        P = np.array([r['progress'] for r in W]); O = np.array([r['off'] for r in W])
        print(f'  SWEEP prog {P.mean():.3f} p10 {np.percentile(P,10):.3f} min {P.min():.3f} | off {O.mean():.3f} p90 {np.percentile(O,90):.3f} max {O.max():.3f} | stuck {np.mean([r["stuck"] for r in W]):.3f} drift {max(r["drift"] for r in W):.3f} jerky {sum(r["jerky"] for r in W)} lim {sum(r["lim_viol"]>0 for r in W)} vel {sum(r["vel_viol"]>0 for r in W)} nan {sum(r["nan"] for r in W)} ms {max(r["ms_p99"] or 0 for r in W):.2f}')
    if S:
        print(f'  SCEN mean prog {np.mean([r["progress"] for r in S.values()]):.3f} off {np.mean([r["off"] for r in S.values()]):.3f} stuck {np.mean([r["stuck"] for r in S.values()]):.3f}')
