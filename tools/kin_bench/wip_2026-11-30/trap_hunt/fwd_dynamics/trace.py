#!/usr/bin/env python3
"""Tick-by-tick trace of a trapfind case through a fwd_dynamics solver file.

usage: trace.py <solver.py> <case_id> [--ticks 100] [--every 5] [--params '{}']
"""
import argparse
import json
import math
import os
import sys

import numpy as np

S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench')
from kin import ArmKin, rot_log  # noqa: E402
import run as benchrun  # noqa: E402

WT = np.diag([1, 1, 1, .25, .25, .25])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solver')
    ap.add_argument('cid', type=int)
    ap.add_argument('--ticks', type=int, default=100)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--params', default='{}')
    a = ap.parse_args()
    db = json.load(open(S + '/trap/cases.json'))
    c = db['cases'][a.cid]
    assert c['id'] == a.cid
    q0 = np.array(db['configs'][c['cfg']]['q0'])
    kin = ArmKin()
    mod = benchrun.load_solver(a.solver)
    sv = mod.make_solver(kin, 0.01, **json.loads(a.params))
    info = {}
    orig_box = sv._solve_box

    def box(A, b, lo, hi):
        x_free = np.linalg.solve(A, b)
        x = orig_box(A, b, lo, hi)
        info['free'] = x_free
        info['fixed'] = [i + 1 for i in range(6) if abs(x[i] - x_free[i]) > 1e-9 and (abs(x[i] - lo[i]) < 1e-12 or abs(x[i] - hi[i]) < 1e-12)]
        info['vb'] = (lo.copy(), hi.copy())
        info['x'] = x.copy()
        return x
    sv._solve_box = box
    orig_lt = sv._limit_torque

    def lt(q):
        t = orig_lt(q)
        info['tlim'] = t
        return t
    sv._limit_torque = lt
    print(f"case {a.cid} cfg {c['cfg']} {c['cat']} {c['cmd']} label {c['label']}/{c['label_strict']} p1={c['progress1']:.2f} "
          f"pf={c['reach_lim'].get('path_frac')} near={c['near_limit']}")
    print('q0 =', np.round(q0, 3).tolist(), ' lo', kin.lower.round(2).tolist(), ' hi', kin.upper.round(2).tolist())
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    q = q0.copy()
    sv.reset(q)
    cmd = np.zeros(6)
    tot_al = tot_c = 0.0
    for k in range(a.ticks):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        info.clear()
        qn = sv.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd
        nc = np.linalg.norm(wc)
        al = float(wa @ wc) / nc
        of = float(np.linalg.norm(wa - al * wc / nc))
        tot_al += al * .01
        tot_c += nc * .01
        if k % a.every == 0 or k == a.ticks - 1:
            print(f"t{k:3d} prog={al / nc:+.2f} off={of / nc:.2f} cum={tot_al / tot_c:+.2f} q={np.round(qn, 3).tolist()} "
                  f"qd={np.round(sv.qd, 2).tolist()} fixed={info.get('fixed')} {sv.dbg}")
            if 'free' in info:
                print(f"      free={np.round(info['free'], 2).tolist()} tlim={np.round(info.get('tlim', np.zeros(6)), 2).tolist()}")
        q = qn


if __name__ == '__main__':
    main()
