#!/usr/bin/env python3
"""Attribute the period-2 chatter in visible random_joystick (J2, ticks ~1464-1558) and
holdout random_holdout_boot (J2/J3 ~773) to a feature by switching flags off; trace the first one."""
import sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from chatter import SCS, runs, drive_sc  # noqa
from adv import MODS  # noqa
from hwlib import KIN, DT, ramp  # noqa
M = MODS['merged']
for sn in ('random_joystick', 'H:random_holdout_boot'):
    for p in ({}, dict(stop_creep=False), dict(creep_budget=False), dict(boot_unfold=False), dict(elbow_cross=False),
              dict(sh_escape=False), dict(sw_prop=False, sw_branch=False, sw_couple=False), dict(hygiene=False)):
        Q = drive_sc(M, SCS[sn], p)
        qdd = np.diff(np.diff(Q, axis=0), axis=0) / DT / DT
        r = runs(qdd)
        print(sn, p, 'runs', len(r), 'ticks', sum(x[2] for x in r), r[:2])
# trace
sc = SCS['random_joystick']
s = M.make_solver(KIN, DT); q = np.asarray(sc['q0'], float); s.reset(q.copy())
Rw = KIN.R_world_base; cmd = np.zeros(6); k = 0; qdp = np.zeros(6)
for dur, vw, ww in sc['segs']:
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for _ in range(int(round(dur / DT))):
        cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        qd = (qn - q) / DT
        if 1458 <= k <= 1480:
            print(k, 'q', np.round(q, 3), 'qd', np.round(qd, 3), 'f', round(s._fstop, 3), 'g', round(s._g_stop, 3),
                  'cb', round(s.cb_acc, 4), 'u', round(s.diag['u'], 3), 'pin', s._pin, 'resp', round(s._resp, 3),
                  'boot', round(s.diag['boot'], 3), 's', round(s.diag['s_l'], 3), round(s.diag['s_a'], 3))
        q = qn; k += 1
