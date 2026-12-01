#!/usr/bin/env python3
"""Cluster TRAP / SLOW cases of a trapfind result file.  usage: cluster.py res.json [res_ref.json]"""
import collections
import json
import sys

import numpy as np

S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench')
sys.path.insert(0, S + '/trap')
from kin import ArmKin  # noqa: E402
import trapfind as tf  # noqa: E402

kin = ArmKin()
db = json.load(open(S + '/trap/cases.json'))
cfgs = db['configs']
res = json.load(open(sys.argv[1]))['results']
ref = {r['id']: r for r in json.load(open(sys.argv[2]))['results']} if len(sys.argv) > 2 else None


def sing(q):
    q = np.asarray(q)
    t = []
    if abs(q[4]) < 0.15:
        t.append('wrist')
    if abs(q[2] - 2.9727) < 0.15:
        t.append('stretch')
    if q[2] < 0.15:
        t.append('folded')
    if tf.wrist_centre_radius(kin, q) < 0.05:
        t.append('shoulder')
    return '+'.join(t) or '-'


def ctype(c):
    return 'lin' if c[1:] in 'xyz' else ('tool' if 'tool' in c else 'rot')


for key in ('trap', 'trap_path', 'trap_strict', 'slow', 'slow_strict'):
    sel = [r for r in res if r[key]]
    print(f'== {key}: {len(sel)}')
    if key in ('trap_path', 'trap_strict') or len(sel) <= 12:
        for r in sel:
            q0 = cfgs[r['cfg']]['q0']
            extra = f" ref={ref[r['id']]['progress']:.2f}" if ref else ''
            print(f"   id={r['id']} cfg={r['cfg']} {r['cat']} {r['cmd']} {r['label']}/{r['label_strict']} p1={r['progress1']:.2f} "
                  f"pf={r['path_frac']} prog={r['progress']:.3f} early={r['p_early']:.3f} off={r['off']:.2f} near={r['near_limit']} "
                  f"sing={sing(q0)} q0={np.round(q0, 2).tolist()}{extra}")
    for name, f in (('near', lambda r: ','.join(r['near_limit']) or '-'),
                    ('sing', lambda r: sing(cfgs[r['cfg']]['q0'])),
                    ('ctype', lambda r: ctype(r['cmd'])),
                    ('cmd', lambda r: r['cmd']),
                    ('lab_strict', lambda r: r['label_strict']),
                    ('cat', lambda r: r['cat']),
                    ('pf', lambda r: r['path_frac'])):
        cnt = collections.Counter(f(r) for r in sel)
        print(f'   {name}: ' + ', '.join(f'{k}:{v}' for k, v in cnt.most_common(14)))
if ref:
    a = np.array([r['progress'] for r in res])
    b = np.array([ref[r['id']]['progress'] for r in res])
    print('mean progress', a.mean().round(3), 'ref', b.mean().round(3))
    for lab in ('FEASIBLE_1ST', 'RECONFIG_NEAR', 'RECONFIG_FAR', 'BLOCKED_LIMIT', 'BLOCKED_WORKSPACE'):
        m = np.array([r['label_strict'] == lab for r in res])
        if m.any():
            print(f'  strict {lab:18s} n={m.sum():4d} prog {a[m].mean():.3f} (ref {b[m].mean():.3f})  stuck<0.15 {np.sum(a[m] < .15)} (ref {np.sum(b[m] < .15)})')
