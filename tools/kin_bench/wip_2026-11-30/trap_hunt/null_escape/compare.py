#!/usr/bin/env python3
"""Re-run selected trapfind cases with several solvers (1.0 s ramped command).
usage: compare.py out.json --sel trap|slow_strict|blocked|ids:1,2,3 --res res.json sol1.py [sol2.py ...] [--workers 2]"""
import argparse, json, os, sys, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
from kin import ArmKin  # noqa
import run as benchrun  # noqa

db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
CASES = {c['id']: dict(c, q0=db['configs'][c['cfg']]['q0']) for c in db['cases']}
_M = {}


def task(a):
    path, cid, params = a
    if path not in _M:
        _M[path] = benchrun.load_solver(path)
    kin = _M.setdefault('kin', ArmKin())
    c = CASES[cid]
    v, w = np.array(c['v_world']), np.array(c['w_world'])
    r = benchrun.run_scenario(_M[path], kin, dict(q0=c['q0'], segs=[(0.3, v, w), (0.7, v, w)]), params)
    return path, cid, dict(progress=r['progress'], off=r['off'], p_early=r['segments'][0]['progress'],
                           jerky=r['jerky'], qdd_pk=r['qdd_pk'], q_final=r['q_final'], lim_viol=r['lim_viol'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('solvers', nargs='+')
    ap.add_argument('--sel', default='trap')
    ap.add_argument('--res', default=os.path.join(SP, 'trap', 'res_null_escape.json'))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--params', default='{}')
    a = ap.parse_args()
    R = {r['id']: r for r in json.load(open(a.res))['results']}
    if a.sel.startswith('ids:'):
        ids = [int(x) for x in a.sel[4:].split(',')]
    elif a.sel == 'blocked':
        ids = [i for i, r in R.items() if r['label_strict'].startswith('BLOCKED')]
    elif a.sel == 'all':
        ids = sorted(R)
    else:
        ids = [i for i, r in R.items() if r[a.sel]]
    params = json.loads(a.params)
    jobs = [(s, i, params if 'ref' not in s else {}) for s in a.solvers for i in ids]
    with mp.Pool(min(2, a.workers)) as pool:
        out = pool.map(task, jobs, chunksize=4)
    res = {}
    for s, i, r in out:
        res.setdefault(s, {})[i] = r
    json.dump(dict(ids=ids, res=res), open(a.out, 'w'))
    for s in a.solvers:
        P = np.array([res[s][i]['progress'] for i in ids]); O = np.array([res[s][i]['off'] for i in ids])
        print(f'{os.path.basename(s):20s} n={len(ids)} prog {P.mean():.3f} off {O.mean():.3f} stuck(<.15) {(P < .15).sum()}')


if __name__ == '__main__':
    main()
