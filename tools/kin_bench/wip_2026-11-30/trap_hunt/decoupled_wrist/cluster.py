"""Cluster TRAP / SLOW cases of a trapfind result file."""
import json, sys, os, collections
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
from kin import ArmKin
import trapfind as tf
kin = ArmKin()
res = json.load(open(sys.argv[1]))
db = json.load(open(S + '/trap/cases.json'))
cases = {c['id']: c for c in db['cases']}
cfgs = db['configs']
other = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
obyid = {r['id']: r for r in other['results']} if other else {}
print(json.dumps(res['summary']['by_label'], indent=0)[:0])
def feat(r):
    q = np.array(cfgs[r['cfg']]['q0'])
    c = cases[r['id']]
    return dict(J5=abs(q[4]), q3=q[2], d3s=tf.Q3_STRETCH - q[2], rwc=tf.wrist_centre_radius(kin, q),
                near=','.join(r['near_limit']) or '-', off1=c['off1'], lim1=','.join(c['lim_active_1st']) or '-')
def cmdtype(cmd):
    k = cmd[1:]
    return 'lin' if k in 'xyz' else ('tool' if k.startswith('tool') else 'rot')
for key in ('trap', 'trap_path', 'trap_strict', 'slow', 'slow_strict'):
    print(key, sum(r[key] for r in res['results']))
sel = [r for r in res['results'] if r['trap']]
print('\n=== TRAP cases', len(sel))
cnt = collections.Counter()
for r in sorted(sel, key=lambda r: r['progress']):
    f = feat(r)
    sing = []
    if f['J5'] < 0.06: sing.append('wrist')
    if abs(f['d3s']) < 0.15: sing.append('stretch')
    if f['q3'] < 0.12: sing.append('folded')
    if f['rwc'] < 0.03: sing.append('shoulder')
    cl = (f['near'] if f['near'] != '-' else 'nolim') + '|' + ('+'.join(sing) or 'nosing') + '|' + cmdtype(r['cmd'])
    cnt[cl] += 1
    o = obyid.get(r['id'])
    print(f"id={r['id']:4d} {r['cat']:13s} {r['cmd']:8s} {r['label_strict']:17s} p1={r['progress1']:.2f} off1={f['off1']:.2f} pf={r['path_frac']} dq={r['dq_reach']} "
          f"prog={r['progress']:.3f} pe={r['p_early']:.3f} off={r['off']:.3f} near={f['near']} lim1={f['lim1']} J5={f['J5']:.3f} q3={f['q3']:.2f} rwc={f['rwc']:.3f}"
          + (f" | other prog={o['progress']:.3f}" if o else '') + (' STRICT' if r['trap_strict'] else '') + (' PATH' if r['trap_path'] else ''))
print('\n=== clusters (near|sing|cmd)')
for k, v in cnt.most_common(): print(f'{v:4d} {k}')
# by near-limit joint (any)
jc = collections.Counter()
for r in sel:
    for j in (r['near_limit'] or ['none']): jc[j] += 1
print('near-limit joint counts', dict(jc))
print('by cmd', dict(collections.Counter(r['cmd'] for r in sel)))
print('by cat', dict(collections.Counter(r['cat'] for r in sel)))
print('by label_strict', dict(collections.Counter(r['label_strict'] for r in sel)))
if other:
    both = sum(1 for r in sel if obyid[r['id']]['trap'])
    print(f'also trap in other: {both}/{len(sel)}; other traps not here: {sum(1 for r in other["results"] if r["trap"] and not next(x for x in sel+[{"id":-1}] if True))}')
