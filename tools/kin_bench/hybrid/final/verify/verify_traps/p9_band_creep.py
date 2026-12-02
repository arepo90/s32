"""P9: blocked commands inside the boot-unfold band (J2 near 0 or J3 near 0) and at the shoulder axis.
Roll into the J6 stop / push a pinned J5 for 5 s: does the tool creep (boot unfold pull, shoulder bias)?
usage: p9_band_creep.py"""
import json
import numpy as np
from common import load, gates, kin, MERGED, BASE, O, WR, V, X, Y, Z, tool_p, viol

POSES = {
    'J2band_-0.2': [0.0, -0.2, 1.8, 0.0, -0.9, 0.0],
    'J2band_-0.4': [0.3, -0.4, 2.2, 0.0, -0.6, 0.0],
    'J3band_0.2': [0.0, -1.2, 0.2, 0.0, -0.9, 0.0],
    'J3band_0.35': [0.4, -1.6, 0.35, 0.3, -0.7, 0.0],
    'corner_0.3': [0.0, -0.3, 0.3, 0.0, -0.9, 0.0],
    'ready': list(gates.READY),
    'shoulder': [0.0, -0.682207, 1.34, 0.0, -0.5, 0.0],
}
res = {}
mods = [('merged', load(MERGED), {}), ('merged_nobu', load(MERGED), {'boot_unfold': False}), ('base', load(BASE), {})]
for pn, q0 in POSES.items():
    q0 = np.array(q0, float)
    T, z, p = kin.frames(q0)
    a6 = kin.R_world_base @ z[5]
    for cmd, segs_fn in (('roll_J6stop', lambda s: [(5.0, O, s * WR * a6)]),):
        for sgn in (1.0, -1.0):
            row = {}
            for tag, mod, prm in mods:
                Q, C = gates.episode(mod, kin, q0, segs_fn(sgn) + [(0.5, O, O)], prm)
                hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
                cr = 0.0 if hit is None else float(np.linalg.norm(tool_p(Q[-1]) - tool_p(Q[hit])))
                dq23 = 0.0 if hit is None else float(np.abs(Q[-1][1:3] - Q[hit][1:3]).sum())
                row[tag] = dict(creep=round(cr, 4), dq23=round(dq23, 3), hit=hit, viol=viol(Q))
            res[f'{pn}|{cmd}{"+" if sgn > 0 else "-"}'] = row
            print(f'{pn:14s} {cmd}{"+" if sgn > 0 else "-"}', row, flush=True)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
