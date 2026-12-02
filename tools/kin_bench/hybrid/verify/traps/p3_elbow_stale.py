"""P3: after a tangential command carries q3 THROUGH q3* (elbow_cross), elbow_side is stale while q3 is
inside the band. Then push outward (band re-armed on the wrong side?) and then inward.
Tracks min |q3-q3*| during the outward push and the inward progress afterwards.
usage: p3_elbow_stale.py"""
import json
import numpy as np
from common import load, node_episode, READY, X, Y, Z, O, V, met, viol, MERGED, BASE, qdd_peak

Q3S = 2.97289
res = {}
cases = {
    'x4_z1_x2_-x2': [(4.0, V * X, O), (1.0, V * Z, O), (2.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_z1_x2_rel_-x2': [(4.0, V * X, O), (1.0, V * Z, O), (2.0, V * X, O), (0.7, O, O), (2.0, -V * X, O),
                         (0.5, O, O)],
    'x4_z0.5_x1_-z1_-x2': [(4.0, V * X, O), (0.5, V * Z, O), (1.0, V * X, O), (1.0, -V * Z, O),
                           (2.0, -V * X, O), (0.5, O, O)],
    'x4_y2_x2_-x2': [(4.0, V * X, O), (2.0, V * Y, O), (2.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)],
    'x4_zx_osc': [(4.0, V * X, O)] + [(0.4, V * Z, O), (0.4, V * X, O)] * 6 + [(2.0, -V * X, O), (0.5, O, O)],
}
for tag, path, prm in (('merged', MERGED, {}), ('merged_noX', MERGED, {'elbow_cross': False}), ('base', BASE, {})):
    mod = load(path)
    for name, segs in cases.items():
        Q, C = node_episode(mod, READY, segs, prm)
        t_end = [0]
        for d, _, _ in segs:
            t_end.append(t_end[-1] + int(round(d * 100)))
        q3 = Q[:, 2]
        n_in = t_end[-3]   # start of the final inward segment
        r = dict(min_gap=round(float(np.min(np.abs(q3[400:n_in] - Q3S))), 5),
                 ticks_in_1mrad=int(np.sum(np.abs(q3[400:n_in] - Q3S) < 1e-3)),
                 n_cross=int(np.sum(np.diff(np.sign(q3[400:] - Q3S)) != 0)),
                 q3_before_in=round(float(q3[n_in]), 4),
                 prog_all=round(met(Q, C)['progress'], 3),
                 inward=round(met(Q, C, slice(n_in, n_in + 200))['progress'], 3),
                 inward_0p3=round(met(Q, C, slice(n_in, n_in + 30))['progress'], 3),
                 qdd=round(qdd_peak(Q), 1), viol=viol(Q))
        res[f'{tag}:{name}'] = r
        print(f'{tag}:{name}', r, flush=True)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
