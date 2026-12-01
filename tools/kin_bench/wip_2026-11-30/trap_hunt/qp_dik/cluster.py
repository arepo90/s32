"""Cluster TRAP / SLOW cases of a trapfind result file by limit, singularity proximity, command."""
import json, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TRAP = os.path.dirname(HERE)
sys.path.insert(0, TRAP)
import trapfind as tf  # noqa
from kin import ArmKin  # noqa

res_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(TRAP, 'res_qp_dik.json')
R = json.load(open(res_path))['results']
db = json.load(open(os.path.join(TRAP, 'cases.json')))
cfgs, cases = db['configs'], {c['id']: c for c in db['cases']}
kin = ArmKin()


def cmdtype(c):
    if c in ('+x', '-x', '+y', '-y', '+z', '-z'):
        return 'lin'
    if 'tool' in c:
        return 'tool'
    return 'ang'


def sing(q):
    tags = []
    if abs(q[4]) < 0.15:
        tags.append('wrist')
    if abs(q[2] - 2.9727) < 0.2:
        tags.append('stretch')
    if q[2] < 0.2:
        tags.append('folded')
    if tf.wrist_centre_radius(kin, q) < 0.05:
        tags.append('shoulder')
    return tags


def feat(r):
    q = np.array(cfgs[r['cfg']]['q0'])
    c = cases[r['id']]
    return dict(near=r['near_limit'], sing=sing(q), q5=q[4], q3=q[2], rwc=tf.wrist_centre_radius(kin, q),
                act1=c['lim_active_1st'], past=c['reach_rel'].get('past_limits'), ct=cmdtype(r['cmd']))


for key in ('trap', 'trap_path', 'trap_strict', 'slow', 'slow_strict'):
    sub = [r for r in R if r[key]]
    print(f'== {key}: {len(sub)}')
    if not sub:
        continue
    cn = collections.Counter()
    for r in sub:
        f = feat(r)
        k = (','.join(f['near']) or '-', ','.join(f['sing']) or '-', f['ct'])
        cn[k] += 1
    for k, n in cn.most_common(25):
        print(f'  {n:4d}  near={k[0]:12s} sing={k[1]:14s} {k[2]}')
    print('  by cmd:', dict(collections.Counter(r['cmd'] for r in sub).most_common()))
    print('  by cat:', dict(collections.Counter(r['cat'] for r in sub).most_common()))
    print('  by near joint:', dict(collections.Counter(j for r in sub for j in (r['near_limit'] or ['-'])).most_common()))
    print('  by sing:', dict(collections.Counter(s for r in sub for s in (sing(np.array(cfgs[r['cfg']]['q0'])) or ['-'])).most_common()))
    print('  by label_strict:', dict(collections.Counter(r['label_strict'] for r in sub).most_common()))
    print('  path_frac hist:', dict(collections.Counter(r['path_frac'] for r in sub).most_common()))

if len(sys.argv) > 2:
    other = {r['id']: r for r in json.load(open(sys.argv[2]))['results']}
    for key in ('trap', 'trap_path', 'trap_strict', 'slow_strict'):
        a = {r['id'] for r in R if r[key]}
        b = {i for i, r in other.items() if r[key]}
        print(f'{key}: this {len(a)}, other {len(b)}, both {len(a & b)}, only-this {len(a - b)}')
