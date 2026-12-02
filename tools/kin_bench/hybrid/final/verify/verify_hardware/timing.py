#!/usr/bin/env python3
"""step() wall time under the current machine load: random joystick (ramped) from READY and random
poses, j6_hold (pinned -> free-probe re-solve), shoulder exact, boot q=0, fine pose.
    nice -n 19 env OMP_NUM_THREADS=1 python3 hybrid/verify_hardware/timing.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import KIN, MERGED, BASE, DT, V, WR, READY, load, ramp  # noqa: E402
from adv import rand_targets, rand_q  # noqa: E402

X, Y, Z = np.eye(3)
O = np.zeros(3)


def timed(mod, q0, tl):
    s = mod.make_solver(KIN, DT)
    q = np.asarray(q0, float).copy()
    s.reset(q.copy())
    Rw = KIN.R_world_base
    cmd = np.zeros(6)
    ts = []
    for tg in tl:
        tgt = np.zeros(6) if tg is None else np.concatenate([Rw.T @ tg[:3], Rw.T @ tg[3:]])
        cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
        t0 = time.perf_counter()
        q = s.step(q.copy(), cmd.copy())
        ts.append(time.perf_counter() - t0)
    return ts


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    a6 = KIN.R_world_base @ KIN.frames(READY)[1][5]
    eps = [(READY, rand_targets(np.random.default_rng(1), 3000))]
    eps += [(rand_q(rng), rand_targets(np.random.default_rng(50 + i), 1000)) for i in range(8)]
    eps += [(READY, [np.concatenate([O, WR * a6])] * 1000)]
    eps += [(np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0]), [np.concatenate([V * Y, O])] * 300)]
    eps += [(np.zeros(6), [np.concatenate([O, WR * Z])] * 300)]
    eps += [(np.zeros(6), rand_targets(np.random.default_rng(9), 1000))]
    for name, path in (('merged', MERGED), ('base', BASE)):
        mod = load(path, name + '_t')
        ts = []
        for q0, tl in eps:
            ts += timed(mod, q0, tl)
        ts = np.array(ts) * 1e3
        print(f'{name:7s} n={len(ts)} median={np.median(ts):.3f} p99={np.percentile(ts, 99):.3f} '
              f'p99.9={np.percentile(ts, 99.9):.3f} max={ts.max():.3f} ms  >5ms: {int(np.sum(ts > 5))}  >10ms: {int(np.sum(ts > 10))}')
