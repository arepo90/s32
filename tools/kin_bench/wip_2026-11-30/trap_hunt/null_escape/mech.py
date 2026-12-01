#!/usr/bin/env python3
"""Per-case mechanism attribution for null_escape-style solvers (reads solver.info each tick).
usage: mech.py <ids-file-json-or-sel> [solver.py]"""
import json, os, sys, collections, multiprocessing as mp
import numpy as np
SP = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench')
from kin import ArmKin, rot_log  # noqa
import run as benchrun  # noqa
db = json.load(open(SP + '/trap/cases.json'))
CASES = {c['id']: c for c in db['cases']}
PATH = sys.argv[2] if len(sys.argv) > 2 else SP + '/cands/null_escape/solver.py'
WT = np.array([1, 1, 1, .25, .25, .25])


def one(cid):
    kin = ArmKin(); mod = benchrun.load_solver(PATH)
    c = CASES[cid]; q = np.array(db['configs'][c['cfg']]['q0'], float)
    S = mod.make_solver(kin, .01); S.reset(q.copy())
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])]); cmd = np.zeros(6)
    st = collections.Counter(); rev = 0; qd_prev = None; late_qd = []
    for t in range(100):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        S.info = {}
        qn = np.asarray(S.step(q.copy(), cmd.copy()), float)
        I = S.info; qd = (qn - q) / .01
        if t >= 30:
            st['esc'] += I.get('esc', False)
            st['esc_disagree'] += I.get('esc', False) and not I.get('esc_agree', True)
            st['sat'] += I.get('sat', 0) > 0
            st['uni'] += I.get('uni_w', 0) > 0.5
            st['rho0'] += I.get('rho', 1) < 0.2
            late_qd.append(np.abs(qd).max())
            if qd_prev is not None:
                rev += int(np.sum((qd * qd_prev < 0) & (np.abs(qd) > 0.02) & (np.abs(qd_prev) > 0.02)))
        qd_prev = qd; q = qn
    return cid, dict(st), rev, float(np.mean(late_qd))


if __name__ == '__main__':
    sel = sys.argv[1]
    R = {r['id']: r for r in json.load(open(SP + '/trap/res_null_escape.json'))['results']}
    ids = [i for i, r in R.items() if r[sel]] if sel in ('trap', 'slow_strict') else [int(x) for x in sel.split(',')]
    with mp.Pool(2) as p:
        out = p.map(one, ids)
    cl = collections.Counter()
    rows = []
    for cid, st, rev, lq in out:
        r = R[cid]
        n = 70
        if st.get('esc', 0) > n / 2:
            k = 'escape-active' + ('(disagree)' if st.get('esc_disagree', 0) > n / 2 else '(agree)')
        elif st.get('sat', 0) > n / 2:
            k = 'limit-sat' + ('+uniform' if st.get('uni', 0) > n / 2 else '+SNS')
        elif st.get('rho0', 0) > n / 2:
            k = 'ratio-cap(no sat, no esc)'
        else:
            k = 'other'
        cl[k] += 1
        rows.append((k, cid, r['cat'], r['cmd'], r['label_strict'], ','.join(r['near_limit']), r['progress'], st, rev, lq))
    for k, v in cl.most_common():
        print(v, k)
    for x in sorted(rows, key=lambda x: (x[0], x[6])):
        print('%-28s %5d %-13s %-8s %-17s %-14s prog %.3f rev %d late|qd| %.3f %s' % x[:7] + (x[8], x[9], x[7]) if False else
              '%-28s %5d %-13s %-8s %-17s %-14s prog %.3f rev %3d late|qd|max %.3f %s' % (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[8], x[9], x[7]))
