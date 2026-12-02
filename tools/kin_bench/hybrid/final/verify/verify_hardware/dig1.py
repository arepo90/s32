#!/usr/bin/env python3
"""Dig into: (a) steps pose 8 tick 1965 accel spike 30 rad/s^2; (b) J1+ pinned 'into' chatter (11 flips);
(c) OOR joint moving further out while still out of range."""
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import KIN, DT, V, WR, READY, drive, segs  # noqa: E402
from adv import MODS, rand_targets, rand_q  # noqa: E402

X, Y, Z = np.eye(3)
O = np.zeros(3)
M = MODS['merged']
what = sys.argv[1]

if what == 'a':
    rng = np.random.default_rng(1)
    poses = [READY] + [rand_q(rng) for _ in range(12)]
    tl = rand_targets(np.random.default_rng(108), 2000)
    q0 = poses[8]
    print('q0', np.round(q0, 4))
    r = drive(M, q0, tl, ramped=False)
    C = r['C']
    qd = np.diff(C, axis=0) / DT
    qdd = np.diff(qd, axis=0) / DT
    k = 1965
    for t in range(k - 4, k + 5):
        print(t, 'q', np.round(C[t + 1], 4), 'qd', np.round(qd[t], 3), 'qdd', np.round(qdd[t], 1),
              'tw', np.round(r['T'][t], 3))
    # replay with diag
    s = M.make_solver(KIN, DT)
    s.reset(q0.copy())
    q = q0.copy()
    for t in range(k + 3):
        q = s.step(q, r['T'][t])
        if t >= k - 3:
            d = s.diag
            print(t, 'lb', np.round(d['lb'], 3), 'ub', np.round(d['ub'], 3), 'u', round(d['u'], 3),
                  'elbow_on', s._elbow_on, 'side', s.elbow_side, 'q3*', round(s.elbow_q3, 4))
    for name, flag in (('elbow_cross off', dict(elbow_cross=False)), ('creep_budget off', dict(creep_budget=False)),
                       ('stop_creep off', dict(stop_creep=False)), ('hygiene off', dict(hygiene=False)),
                       ('recentre off', dict(elbow_recentre=False))):
        r2 = drive(M, q0, tl, ramped=False, params=flag)
        qd2 = np.diff(r2['C'], axis=0) / DT
        print(name, 'amax', round(float(np.abs(np.diff(qd2, axis=0)).max() / DT), 2))

if what == 'b':
    j, side = 0, 1
    q0 = READY.copy()
    q0[j] = KIN.upper[j]
    J = KIN.jacobian(q0)
    tw = J[:, j] * side
    tw = tw / max(np.linalg.norm(tw[:3]) / V, np.linalg.norm(tw[3:]) / WR)
    print('twist base', np.round(tw, 4))
    for params in ({}, dict(creep_budget=False), dict(stop_creep=False), dict(sh_escape=False),
                   dict(sw_prop=False, sw_branch=False, sw_couple=False), dict(boot_unfold=False)):
        r = drive(M, q0, [tw] * 300 + [None] * 60, world=False, params=params)
        C = r['C']
        qd = np.diff(C, axis=0) / DT
        fl = []
        for jj in range(6):
            v = qd[:, jj]
            sg = np.sign(np.where(np.abs(v) > 0.05, v, 0))
            nz = sg[sg != 0]
            fl.append(int(np.sum(nz[1:] != nz[:-1])))
        p = np.array([KIN.fk(c)[:3, 3] for c in C])
        print(params, 'flips/joint', fl, 'tool travel m', round(float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))), 4),
              'net', round(float(np.linalg.norm(p[300] - p[0])), 4))
    r = drive(M, q0, [tw] * 300, world=False)
    qd = np.diff(r['C'], axis=0) / DT
    for t in range(0, 300, 10):
        print(t, np.round(qd[t], 3))

if what == 'c':
    tl = segs([(2.0, V * Z, O), (1.0, None, None)])
    for j, side, amt in ((4, -1, 0.05), (0, 1, 0.3), (5, 1, 0.3), (5, -1, 0.01)):
        q0 = READY.copy()
        q0[j] = (KIN.upper[j] + amt) if side > 0 else (KIN.lower[j] - amt)
        r = drive(M, q0, tl)
        C = r['C']
        out = (C[:, j] - KIN.upper[j]) if side > 0 else (KIN.lower[j] - C[:, j])
        d = np.diff(out)
        mask = out[1:] > 0
        oor_ticks = int(np.sum(out > 0))
        print(f'J{j+1} side {side} amt {amt}: out-of-range ticks {oor_ticks}, max outward step while OOR '
              f'{float(d[mask[:len(d)]].max()) if mask.any() else 0:.2e}, '
              f'max outward step after re-entry {float(d[~mask].max()) if (~mask).any() else 0:.2e}, '
              f'min margin after re-entry {float(-out[oor_ticks:].max()) if oor_ticks < len(out) else 0:.4f}')
