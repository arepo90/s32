"""P4b: which flags make the elbow-flip trap (x4, z0.5, release+reset, x1, -x2)."""
import numpy as np
from common import load, node_episode, READY, X, Z, O, V, met, MERGED
segs = [(4.0, V * X, O), (0.5, V * Z, O), (0.7, O, O), (1.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)]
mod = load(MERGED)
for prm in ({}, {'elbow_cross': False}, {'elbow_probe': False}, {'elbow_recentre': False},
            {'elbow_probe': False, 'elbow_recentre': False}, {'stop_creep': False}, {'elb_out': 0.0}, {'elb_out': 0.6}):
    for rr in (True, False):
        Q, C = node_episode(mod, READY, segs, prm, reset_on_hold=rr)
        print(prm, 'node_reset' if rr else 'no_reset', 'q3 after +z %.4f after x1 %.4f max %.4f' % (Q[450][2], Q[620][2], Q[:, 2].max()),
              'inward 2s %.3f' % met(Q, C, slice(620, 820))['progress'], flush=True)
