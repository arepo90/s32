"""P1b: pulsed j6 roll (0.5 s on / 0.2 s off x 20, node release+reset) with creep_budget off vs on."""
import numpy as np
from common import load, node_episode, kin, READY, O, WR, tool_p, MERGED
a6 = kin.R_world_base @ kin.frames(READY)[1][5]
mod = load(MERGED)
for prm in ({}, {'creep_budget': False}, {'cb_free': 0.005}):
    for on, off, n in ((0.5, 0.2, 20), (1.0, 0.3, 10)):
        segs = []
        for _ in range(n):
            segs += [(on, O, WR * a6), (off, O, O)]
        Q, C = node_episode(mod, READY, segs, prm)
        hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
        print(prm, f'on{on}/off{off}x{n}', 'creep_cm %.2f' % (100 * np.linalg.norm(tool_p(Q[-1]) - tool_p(Q[hit]))), flush=True)
