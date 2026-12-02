"""P4: does a tangential command leave the arm parked at exact stretch or flipped to the other elbow
branch (q3 > q3*) after release + node reset?  usage: p4_elbow_flip.py"""
import json
import numpy as np
from common import load, node_episode, READY, X, Y, Z, O, V, met, viol, MERGED, BASE, qdd_peak
Q3S = 2.97289
cases = {
    'x4_y2_-x2': [(4.0, V * X, O), (2.0, V * Y, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_z1_rel_-x2': [(4.0, V * X, O), (1.0, V * Z, O), (0.7, O, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_z1_rel_z2_-x2': [(4.0, V * X, O), (1.0, V * Z, O), (0.7, O, O), (2.0, V * Z, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_y1_rel_-y2_-x2': [(4.0, V * X, O), (1.0, V * Y, O), (0.7, O, O), (2.0, -V * Y, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_z.5_rel_x1_-x2': [(4.0, V * X, O), (0.5, V * Z, O), (0.7, O, O), (1.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)],
}
res = {}
for tag, path, prm in (('merged', MERGED, {}), ('merged_noX', MERGED, {'elbow_cross': False}), ('base', BASE, {})):
    mod = load(path)
    for name, segs in cases.items():
        Q, C = node_episode(mod, READY, segs, prm)
        t = np.cumsum([0] + [int(round(d * 100)) for d, _, _ in segs])
        n_in = t[-3]
        q3 = Q[:, 2]
        r = dict(q3_traj=[round(float(q3[k]), 4) for k in t[1:]], max_q3=round(float(q3.max()), 4),
                 n_cross=int(np.sum(np.diff(np.sign(q3[400:] - Q3S)) != 0)),
                 ticks_1mrad=int(np.sum(np.abs(q3 - Q3S) < 1e-3)),
                 inward=round(met(Q, C, slice(n_in, n_in + 200))['progress'], 3),
                 inward_0p3=round(met(Q, C, slice(n_in, n_in + 30))['progress'], 3),
                 prog=round(met(Q, C)['progress'], 3), qdd=round(qdd_peak(Q), 1), viol=viol(Q))
        res[f'{tag}:{name}'] = r
        print(f'{tag}:{name}', r, flush=True)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
