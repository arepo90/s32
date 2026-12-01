"""Cluster TRAP / SLOW cases of a trapfind result file.
usage: python3 cluster.py res.json [res_ref.json]"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
from kin import ArmKin  # noqa: E402

kin = ArmKin()
db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
cfgs = db['configs']
cases = {c['id']: c for c in db['cases']}
res = json.load(open(sys.argv[1]))
out = res['results']
ref = None
if len(sys.argv) > 2:
    ref = {r['id']: r for r in json.load(open(sys.argv[2]))['results']}


def wc_rad(q):
    T, z, p = kin.frames(np.asarray(q, float))
    d = p[4] - p[0]
    a = z[0]
    return float(np.linalg.norm(d - (d @ a) * a))


def sing_tags(q):
    t = []
    if abs(q[4]) < 0.1:
        t.append('wrist')
    if abs(q[2] - 2.9727) < 0.12:
        t.append('stretch')
    if q[2] < 0.12:
        t.append('folded')
    if wc_rad(q) < 0.04:
        t.append('shoulder')
    return t


def cmdtype(c):
    k = c[1:]
    if k in 'xyz':
        return 'lin'
    if k.startswith('tool'):
        return 'tool'
    return 'ang'


def describe(sel, name):
    print(f'\n===== {name}: {len(sel)}')
    if not sel:
        return
    print(' by cat      ', Counter(r['cat'] for r in sel).most_common())
    print(' by label    ', Counter(r['label'] for r in sel).most_common())
    print(' by strict   ', Counter(r['label_strict'] for r in sel).most_common())
    print(' by cmd      ', Counter(r['cmd'] for r in sel).most_common())
    print(' by cmdtype  ', Counter(cmdtype(r['cmd']) for r in sel).most_common())
    print(' near limit  ', Counter(j for r in sel for j in (r['near_limit'] or ['none'])).most_common())
    print(' n near lims ', Counter(len(r['near_limit']) for r in sel).most_common())
    print(' sing        ', Counter(t for r in sel for t in (sing_tags(cfgs[r['cfg']]['q0']) or ['none'])).most_common())
    pf = [r['path_frac'] or 0.0 for r in sel]
    print(' path_frac   ', Counter(round(x, 1) for x in pf).most_common())
    print(' p_early mean %.3f  prog mean %.3f  off mean %.3f' % (
        np.mean([r['p_early'] for r in sel]), np.mean([r['progress'] for r in sel]), np.mean([r['off'] for r in sel])))
    if ref is not None:
        rp = [ref[r['id']]['progress'] for r in sel]
        print(' ref progress mean %.3f, ref>=0.5: %d, ref>=0.15: %d' % (np.mean(rp), sum(x >= 0.5 for x in rp), sum(x >= 0.15 for x in rp)))


traps = [r for r in out if r['trap']]
slows = [r for r in out if r['slow']]
print('summary ALL', res['summary']['by_label']['ALL'])
print('summary strict ALL', res['summary']['by_label_strict']['ALL'])
describe(traps, 'TRAP')
describe([r for r in traps if r['trap_strict']], 'TRAP_STRICT')
describe([r for r in traps if r['trap_path']], 'TRAP_PATH')
describe(slows, 'SLOW')
describe([r for r in out if r['slow_strict']], 'SLOW_STRICT')
describe([r for r in out if r['label_strict'] == 'FEASIBLE_1ST' and r['progress'] < 0.5], 'STRICT_FEAS prog<0.5')

print('\n-- list strict/path traps + strict slow')
for r in sorted(out, key=lambda r: r['progress']):
    if r['trap_strict'] or r['trap_path'] or r['slow_strict']:
        q = cfgs[r['cfg']]['q0']
        rr = ref[r['id']]['progress'] if ref else float('nan')
        print(f"{'S' if r['trap_strict'] else ('P' if r['trap_path'] else 's')} id={r['id']:4d} cfg={r['cfg']:3d} {r['cat']:13s} {r['cmd']:8s} "
              f"{r['label'][:8]}/{r['label_strict'][:10]:10s} p1={r['progress1']:.2f} pf={r['path_frac']} dq={r['dq_reach']} "
              f"prog={r['progress']:.3f} early={r['p_early']:.3f} off={r['off']:.2f} ref={rr:.3f} near={','.join(r['near_limit']) or '-'} "
              f"sing={','.join(sing_tags(q)) or '-'} q5={q[4]:+.3f} q3={q[2]:.3f} wcr={wc_rad(q):.3f}")
