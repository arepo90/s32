"""Trace of the P4 elbow-flip trap: +x 4 s, +z 0.5 s, release 0.7 s (node hold+reset), +x 1 s, -x 2 s."""
import sys
import numpy as np
from common import load, node_episode, READY, X, Z, O, V, met, MERGED, kin
prm = eval(sys.argv[1]) if len(sys.argv) > 1 else {}
mod = load(MERGED)
segs = [(4.0, V * X, O), (0.5, V * Z, O), (0.7, O, O), (1.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)]
Q, C = node_episode(mod, READY, segs, prm)
for k in list(range(390, 470, 10)) + list(range(520, 1000, 20)):
    T = kin.fk(Q[k]); wc = kin.wrist_center(Q[k])
    print(k, np.round(Q[k], 3), 'tool', np.round(kin.R_world_base @ T[:3, 3], 3), 'cmd', np.round(C[k - 1][:3], 3) if k else '')
print('inward prog', met(Q, C, slice(620, 820)), 'lim lo', kin.lower, 'hi', kin.upper)
