"""Trace a p6 combo case: qd per joint around the peak-qdd tick and tool displacement. usage: combo_trace.py 'pose|cmd' [params]"""
import sys, json
import numpy as np
from common import load, kin, gates, MERGED, BASE, met
import trapfind as tf
src = open(__file__.replace('combo_trace.py', 'p6_combos.py')).read().split('solvers = dict')[0]
ns = {}; exec(src, ns); POSES = ns['POSES']
pn, cn = sys.argv[1].split('|'); p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
q0 = np.clip(np.array(POSES[pn], float), kin.lower, kin.upper)
v, w = tf.command_world(kin, q0, cn)
for tag, path in (('merged', MERGED), ('base', BASE)):
    Q, C = gates.episode(load(path), kin, q0, [(1.5, v, w), (0.5, 0 * v, 0 * w)], p if tag == 'merged' else {})
    qd = np.diff(Q, axis=0) / 0.01; qdd = np.diff(qd, axis=0) / 0.01
    k = int(np.argmax(np.max(np.abs(qdd), axis=1)))
    print(tag, 'peak qdd', np.round(qdd[k], 1), 'tick', k)
    for j in range(max(0, k - 3), min(len(qd), k + 4)):
        print('   ', j, 'q3=%.4f' % Q[j][2], 'qd', np.round(qd[j], 3))
    P = np.array([kin.R_world_base @ kin.fk(q)[:3, 3] for q in Q])
    print('  disp cm at 0.5/1.0/1.5/2.0 s', [np.round((P[k] - P[0]) * 100, 1).tolist() for k in (50, 100, 150, 200)],
          'joint travel', np.round(np.abs(np.diff(Q, axis=0)).sum(0), 2).tolist(), 'q_end', np.round(Q[-1], 3).tolist())
