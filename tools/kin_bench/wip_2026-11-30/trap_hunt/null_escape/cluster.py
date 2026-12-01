#!/usr/bin/env python3
"""Cluster TRAP / SLOW cases of a trapfind result file.
usage: cluster.py res.json [res_other.json]"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
from kin import ArmKin  # noqa: E402

kin = ArmKin()
db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
cfgs = db['configs']
cases = {c['id']: c for c in db['cases']}


def wc_rad(q):
    q = np.asarray(q, float)
    wc = kin.wrist_center(q)
    _, z, p = kin.frames(q)
    a, o = z[0], p[0]
    d = wc - o
    return float(np.linalg.norm(d - (d @ a) * a))


def sing_tags(q):
    t = []
    if abs(q[4]) < 0.15:
        t.append('wrist')
    if abs(q[2] - 2.9727) < 0.2:
        t.append('stretch')
    if q[2] < 0.2:
        t.append('folded')
    if wc_rad(q) < 0.05:
        t.append('shoulder')
    return t


def cmdtype(c):
    k = c.lstrip('+-')
    return 'lin' if k in 'xyz' else ('tool' if k.startswith('tool') else 'rpy')


def main():
    R = json.load(open(sys.argv[1]))
    res = R['results']
    print(R['solver'], 'wall', round(R['wall_s']))
    for key in ('trap', 'trap_path', 'trap_strict', 'slow', 'slow_strict'):
        print(key, sum(r[key] for r in res))
    for key in ('trap', 'slow_strict'):
        sub = [r for r in res if r[key]]
        print(f'\n=== {key}: {len(sub)}')
        cl = collections.Counter()
        for r in sub:
            q = cfgs[r['cfg']]['q0']
            nl = tuple(r['near_limit']) or ('-',)
            st = tuple(sing_tags(q)) or ('-',)
            cl[(','.join(nl), ','.join(st))] += 1
        for k, v in cl.most_common(30):
            print(f'  {v:4d}  lim={k[0]:16s} sing={k[1]}')
        print('  by cmd:', collections.Counter(r['cmd'] for r in sub).most_common())
        print('  by ctype:', collections.Counter(cmdtype(r['cmd']) for r in sub).most_common())
        print('  by strict label:', collections.Counter(r['label_strict'] for r in sub).most_common())
        print('  path_frac hist:', collections.Counter(r['path_frac'] for r in sub).most_common())
    if len(sys.argv) > 2:
        O = {r['id']: r for r in json.load(open(sys.argv[2]))['results']}
        print('\n=== comparison vs', sys.argv[2])
        for key in ('trap', 'trap_strict', 'trap_path', 'slow_strict'):
            a = {r['id'] for r in res if r[key]}
            b = {i for i, r in O.items() if r[key]}
            print(f'  {key}: this {len(a)} other {len(b)} both {len(a & b)} only-this {sorted(a - b)[:30]}')
        dp = np.array([r['progress'] - O[r['id']]['progress'] for r in res])
        print('  progress diff mean %.4f  min %.3f  max %.3f' % (dp.mean(), dp.min(), dp.max()))
        worst = np.argsort(dp)[:10]
        for i in worst:
            r = res[i]
            print(f'    id={r["id"]} {r["cat"]} {r["cmd"]} {r["label_strict"]} prog {r["progress"]:.3f} vs {O[r["id"]]["progress"]:.3f}')


if __name__ == '__main__':
    main()
