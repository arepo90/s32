#!/usr/bin/env python3
"""Period-2 chatter scan on the visible + holdout scenarios (node-like ramped stick, self-fed q).
A chatter run = >= 4 consecutive ticks whose joint acceleration alternates sign with |qdd| > 5 rad/s^2
(i.e. the joint rate zig-zags every 10 ms: a 50 Hz buzz). Also reports qdd peaks > 20.5 rad/s^2.
    nice -n 19 env OMP_NUM_THREADS=1 python3 hybrid/verify_hardware/chatter.py [params-json]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import KIN, MERGED, BASE, ROOT, DT, load, ramp  # noqa: E402
import scenarios  # noqa: E402
from adv import MODS  # noqa: E402

alt = load(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'), 'alt_sc')
SCS = dict(scenarios.build(KIN))
SCS.update({'H:' + k: v for k, v in alt.build(KIN).items()})


def runs(qdd, thr=5.0, minlen=4):
    out = []
    for j in range(6):
        a = qdd[:, j]
        ok = (np.abs(a[:-1]) > thr) & (np.abs(a[1:]) > thr) & (a[:-1] * a[1:] < 0)
        n, start = 0, 0
        for k, f in enumerate(list(ok) + [False]):
            if f:
                if n == 0:
                    start = k
                n += 1
            else:
                if n + 1 >= minlen:
                    out.append((j + 1, start, n + 1, float(np.abs(a[start:start + n + 1]).max())))
                n = 0
    return out


def drive_sc(mod, sc, params):
    s = mod.make_solver(KIN, DT, **params)
    q = np.asarray(sc['q0'], float).copy()
    s.reset(q.copy())
    Rw = KIN.R_world_base
    cmd = np.zeros(6)
    Q = [q.copy()]
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / DT))):
            cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
            q = np.asarray(s.step(q.copy(), cmd.copy()), float)
            Q.append(q.copy())
    return np.array(Q)


if __name__ == '__main__':
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for name, mod in MODS.items():
        tot_t, tot_r, pk = 0, 0, 0
        rows = []
        for sn, sc in SCS.items():
            Q = drive_sc(mod, sc, params if name == 'merged' else {})
            qd = np.diff(Q, axis=0) / DT
            qdd = np.diff(qd, axis=0) / DT
            r = runs(qdd)
            n25 = int(np.sum(np.any(np.abs(qdd) > 20.5, axis=1)))
            pk = max(pk, n25)
            if r or n25:
                rows.append(f'   {sn:28s} runs={len(r)} ticks={sum(x[2] for x in r)} longest={max([x[2] for x in r], default=0)} '
                            f'maxamp={max([x[3] for x in r], default=0):.1f} qdd>20.5:{n25} first={r[:3]}')
            tot_t += sum(x[2] for x in r)
            tot_r += len(r)
        print(f'{name}: chatter runs={tot_r} ticks={tot_t}', flush=True)
        print('\n'.join(rows), flush=True)
