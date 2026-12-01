"""Cluster TRAP / SLOW cases of a trapfind result file.
usage: python3 cluster.py res.json [res_compare.json]"""
import collections
import json
import os
import sys

import numpy as np

S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(S, 'bench'))
sys.path.insert(0, os.path.join(S, 'trap'))
from kin import ArmKin  # noqa
from trapfind import wrist_centre_radius  # noqa

kin = ArmKin()
R = json.load(open(sys.argv[1]))['results']
db = json.load(open(os.path.join(S, 'trap/cases.json')))
cfgs = db['configs']
cases = {c['id']: c for c in db['cases']}
cmp_ = None
if len(sys.argv) > 2:
    cmp_ = {r['id']: r for r in json.load(open(sys.argv[2]))['results']}


def feats(r):
    q = np.array(cfgs[r['cfg']]['q0'])
    wr = wrist_centre_radius(kin, q)
    sing = []
    if abs(q[4]) < 0.1:
        sing.append('wrist')
    if abs(q[2] - 2.9727) < 0.2:
        sing.append('stretch')
    if q[2] < 0.2:
        sing.append('folded')
    if wr < 0.05:
        sing.append('shoulder')
    if abs(q[2] - 2.9727) < 0.15:
        sing.append('ELBOWBAND')
    return q, wr, sing


def kind(cmd):
    c = cmd[1:]
    return 'lin' if c in 'xyz' else ('tool' if c.startswith('tool') else 'rot')


for tag, key in (('TRAP', 'trap'), ('TRAP_STRICT', 'trap_strict'), ('SLOW_STRICT', 'slow_strict'), ('SLOW', 'slow')):
    sub = [r for r in R if r[key]]
    print(f'==== {tag}: {len(sub)}')
    cl = collections.Counter()
    for r in sub:
        q, wr, sing = feats(r)
        nl = ','.join(r['near_limit']) or '-'
        cl[(nl if nl != '-' else 'nolim') + '|' + ('+'.join(sing) or 'nosing') + '|' + kind(r['cmd'])] += 1
    for k, v in cl.most_common(25):
        print(f'  {v:4d}  {k}')
    by = collections.Counter(r['label_strict'] for r in sub)
    print('  strict labels:', dict(by))
    print('  near-limit any:', sum(bool(r['near_limit']) for r in sub), ' in elbow band:',
          sum('ELBOWBAND' in feats(r)[2] for r in sub))
    if tag in ('TRAP', 'TRAP_STRICT', 'SLOW_STRICT'):
        for r in sorted(sub, key=lambda r: r['progress']):
            q, wr, sing = feats(r)
            c = cases[r['id']]
            extra = ''
            if cmp_:
                o = cmp_[r['id']]
                extra = f' | other prog={o["progress"]:.3f} off={o["off"]:.3f}'
            print(f'   id={r["id"]:4d} {r["cat"]:13s} {r["cmd"]:8s} {r["label_strict"]:17s} p1={r["progress1"]:.2f} '
                  f'pf={r["path_frac"]} dq={r["dq_reach"]} prog={r["progress"]:.3f} early={r["p_early"]:.3f} off={r["off"]:.3f} '
                  f'q5={q[4]:+.2f} q3={q[2]:.2f} wr={wr:.3f} near={",".join(r["near_limit"]) or "-"} '
                  f'lim1={",".join(c["lim_active_1st"]) or "-"} off1={c["off1"]}{extra}')
