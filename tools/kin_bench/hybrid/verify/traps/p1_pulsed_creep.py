"""P1: creep budget resets per push. j6_hold geometry (roll about a6 from READY into the J6 stop),
but the stick is pulsed: on for T_on, released for T_off (node release + optional hold/reset), N times.
Reports total tool translation after the J6 stop is first hit.
usage: p1_pulsed_creep.py [solver.py ...]"""
import sys
import json
import numpy as np
from common import (load, node_episode, kin, READY, O, WR, tool_p, viol, MERGED, BASE)

paths = sys.argv[1:] or [MERGED, BASE]
a6 = kin.R_world_base @ kin.frames(READY)[1][5]
out = {}
for path in paths:
    mod = load(path)
    for t_on, t_off, n, rr in ((10.0, 0.0, 1, True), (1.0, 0.3, 10, True), (1.0, 0.7, 10, True),
                              (0.5, 0.2, 20, True), (2.0, 0.7, 5, True), (0.3, 0.3, 30, True)):
        segs = []
        for _ in range(n):
            segs += [(t_on, O, WR * a6)]
            if t_off:
                segs += [(t_off, O, O)]
        Q, C = node_episode(mod, READY, segs, reset_on_hold=rr)
        hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
        creep = 0.0 if hit is None else float(np.linalg.norm(tool_p(Q[-1]) - tool_p(Q[hit])))
        # path length of the creep too
        pl = 0.0 if hit is None else float(sum(np.linalg.norm(tool_p(Q[k + 1]) - tool_p(Q[k]))
                                               for k in range(hit, len(Q) - 1)))
        key = f'{path.split("/")[-2]}:on{t_on}_off{t_off}_x{n}'
        out[key] = dict(creep_m=round(creep, 4), path_m=round(pl, 4), push_s=t_on * n, viol=viol(Q))
        print(key, out[key], flush=True)
json.dump(out, open('/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/'
                    'verify_traps/p1_pulsed_creep.json', 'w'), indent=1)
