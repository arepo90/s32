#!/usr/bin/env python3
"""Worst-case J3 one-tick velocity step from the [MERGE] elbow_cross gate re-arming outside the band.

While the wrist-centre demand is tangential/inward (_elbow_on False) J3 may approach q3* faster than the
band's _vlim(d, a_elb=3) braking curve. When the demand turns radially outward (cos > elb_out) the
band bound ub3 = _vlim(d, 3) is re-applied at once; the accel box yields to it, so J3 steps down.

Method: drive a random stick from poses near the band edge; at every tick where the gate is off,
J3 moves toward q3* and the band edge is near, fork the solver (deepcopy) and turn the stick
radially outward (ramped like the node, or unramped); record the peak J3 |qdd| in the next 30 ticks.
    nice -n 19 env OMP_NUM_THREADS=1 python3 hybrid/verify_hardware/elbow_snap.py
"""
import copy
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import KIN, DT, V, WR, ramp  # noqa: E402
from adv import MODS, rand_targets  # noqa: E402


def outward(q):
    T, z, pj = KIN.frames(q)
    rad = pj[4] - pj[1]
    rad -= (rad @ z[1]) * z[1]
    rad /= np.linalg.norm(rad)
    return np.concatenate([V * rad, np.zeros(3)])       # base frame


def run(mod, params, seed, ramped):
    rng = np.random.default_rng(seed)
    q0 = np.array([rng.uniform(-1, 1), rng.uniform(-2.2, -0.6), rng.uniform(2.3, 2.8),
                   rng.uniform(-1.2, 1.2), rng.uniform(-1.2, -0.3), rng.uniform(-1.2, 1.2)])
    tl = rand_targets(np.random.default_rng(seed + 1000), 1200, hold=(0.2, 1.0))
    s = mod.make_solver(KIN, DT, **params)
    s.reset(q0.copy())
    q, qprev, cmd = q0.copy(), q0.copy(), np.zeros(6)
    best = (0.0, None)
    nfork = 0
    for k, tg in enumerate(tl):
        tgt = np.zeros(6) if tg is None else tg            # base frame targets
        cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)]) if ramped else tgt.copy()
        qd3 = (q[2] - qprev[2]) / DT
        d = (s.elbow_q3 - s.elbow_margin) - q[2]
        if (not getattr(s, '_elbow_on', True)) and s.elbow_side < 0 and qd3 > 0.2 and 0 < d < 0.08 and k % 2 == 0:
            nfork += 1
            s2 = copy.deepcopy(s)
            qa, qb, c2 = qprev.copy(), q.copy(), cmd.copy()
            pk = 0.0
            for i in range(30):
                o = outward(qb)
                c2 = np.concatenate([ramp(c2[:3], o[:3], 1.5), ramp(c2[3:], o[3:], 5.0)]) if ramped else o
                qn = s2.step(qb.copy(), c2)
                acc = abs(((qn[2] - qb[2]) - (qb[2] - qa[2])) / DT / DT)
                pk = max(pk, acc)
                qa, qb = qb, qn
            if pk > best[0]:
                best = (pk, dict(seed=seed, tick=k, q=np.round(q, 4).tolist(), qd3=round(qd3, 3), d=round(d, 4)))
        qn = s.step(q.copy(), cmd.copy())
        qprev, q = q, qn
    return best, nfork


if __name__ == '__main__':
    for ramped in (True, False):
        for name, params in (('merged', {}), ('merged elbow_cross=False', dict(elbow_cross=False))):
            mod = MODS['merged']
            worst, tot = (0.0, None), 0
            for seed in range(24):
                b, n = run(mod, params, seed, ramped)
                tot += n
                if b[0] > worst[0]:
                    worst = b
            print(f"{'ramped' if ramped else 'unramped'} {name}: forks={tot} worst J3 |qdd| after outward turn = "
                  f"{worst[0]:.1f} rad/s^2  at {worst[1]}", flush=True)
