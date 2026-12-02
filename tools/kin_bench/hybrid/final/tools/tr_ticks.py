"""per-tick trace of a scenario window.  python3 tr_ticks.py <scen> t0 t1 '{params}'"""
import json, sys
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
import numpy as np
from chatter import SCS, MODS, DT, KIN, ramp
sc = SCS[sys.argv[1]]; t0, t1 = int(sys.argv[2]), int(sys.argv[3]); p = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
s = MODS['merged'].make_solver(KIN, DT, **p); q = np.asarray(sc['q0'], float).copy(); s.reset(q.copy())
Rw = KIN.R_world_base; cmd = np.zeros(6); t = 0
for dur, vw, ww in sc['segs']:
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for _ in range(int(round(dur / DT))):
        cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
        q = np.asarray(s.step(q.copy(), cmd.copy()), float)
        if t0 <= t <= t1:
            d = s.diag
            print(t, 'q', np.round(q, 3), 'qd', np.round(s.qd_prev, 3), 'boot %.3f u %.2f sl %.2f sa %.2f sp %.2f f %.3f gh %.2f pin %s sh %.3f gate %.2f' % (
                d['boot'], d['u'], d['s_l'], d['s_a'], s.bu_sprev, s._fstop, getattr(s, '_g_hold', 0), s._pin, d['sh'], d['gate']))
        t += 1
    if t > t1:
        break
