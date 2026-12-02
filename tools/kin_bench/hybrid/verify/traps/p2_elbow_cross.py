"""P2: elbow_cross gate. Reach the stretched band (+x 4 s from READY), then command a mostly-tangential
direction with a small outward share (cos below elb_out=0.3, so the band wall is off), then reverse inward.
Does q3 get parked at/through q3* (exact boundary singularity) and does the inward command then stick?
usage: p2_elbow_cross.py"""
import json
import numpy as np
from common import load, node_episode, kin, READY, X, Z, O, V, met, viol, MERGED, BASE, qdd_peak

Q3S = 2.97289
res = {}
for tag, path, prm in (('merged', MERGED, {}), ('merged_noX', MERGED, {'elbow_cross': False}), ('base', BASE, {})):
    mod = load(path)
    for ang in (0.0, 5.0, 10.0, 15.0, 25.0, 45.0):  # deg of outward tilt from +z (tangential) toward +x
        a = np.radians(ang)
        d = np.cos(a) * Z + np.sin(a) * X
        for tang_t in (1.0, 3.0):
            segs = [(4.0, V * X, O), (tang_t, V * d, O), (2.0, -V * X, O), (0.5, O, O)]
            Q, C = node_episode(mod, READY, segs, prm)
            n1, n2 = 400, 400 + int(tang_t * 100)
            q3 = Q[:, 2]
            # radial cos at start of phase 2 (wc rel J2 origin, world frame)
            T, z, p = kin.frames(Q[n1])
            rv = kin.R_world_base @ (p[4] - p[1])
            rv -= (rv @ (kin.R_world_base @ z[1])) * (kin.R_world_base @ z[1])
            cosr = float(rv @ d / np.linalg.norm(rv))
            m2 = met(Q, C, slice(n1, n2))
            m3 = met(Q, C, slice(n2, n2 + 200))
            m3e = met(Q, C, slice(n2, n2 + 50))
            r = dict(cos_out=round(cosr, 3), q3_at_n1=round(float(q3[n1]), 4),
                     min_gap=round(float(np.min(np.abs(q3[n1:n2 + 1] - Q3S))), 4),
                     q3_end_tang=round(float(q3[n2]), 4), crossed=bool(np.any(q3[n1:] > Q3S)),
                     tang_prog=round(m2['progress'], 3), inward_prog=round(m3['progress'], 3),
                     inward_prog_0p5s=round(m3e['progress'], 3), whip_tang=round(m2['whip'], 1),
                     qdd_pk=round(qdd_peak(Q), 1), viol=viol(Q))
            key = f'{tag}:tilt{ang:g}_t{tang_t:g}'
            res[key] = r
            print(key, r, flush=True)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
