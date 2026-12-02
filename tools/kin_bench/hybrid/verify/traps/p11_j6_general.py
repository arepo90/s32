"""P11: does the j6_hold no-creep fix generalise? Random poses (J6 at +/-1.25 so the stop is hit within ~0.7 s),
roll about the tool axis toward that stop for 4 s. Creep = tool translation after the hit; also rotation progress
after the hit (rotation achievable with other joints => creep may be legitimate).
usage: p11_j6_general.py N SEED"""
import json
import sys
import numpy as np
from common import load, kin, gates, MERGED, BASE, O, WR, tool_p, met

n, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
mods = [('merged', load(MERGED), {}), ('base', load(BASE), {})]
rows = []
for k in range(n):
    q0 = rng.uniform(kin.lower + 0.1, kin.upper - 0.1)
    s = rng.choice([-1.0, 1.0])
    q0[5] = 1.25 * s
    T, z, p = kin.frames(q0)
    a6 = kin.R_world_base @ z[5]
    row = dict(k=k, q0=np.round(q0, 3).tolist())
    for tag, mod, prm in mods:
        Q, C = gates.episode(mod, kin, q0, [(4.0, O, s * WR * a6), (0.5, O, O)], prm)
        hit = next((i for i in range(len(Q)) if abs(Q[i][5]) > kin.upper[5] - 0.01), None)
        if hit is None or hit > 390:
            row[tag] = None
            continue
        cr = float(np.linalg.norm(tool_p(Q[-1]) - tool_p(Q[hit])))
        mm = met(Q, C, slice(hit, 400))
        row[tag] = dict(creep_cm=round(cr * 100, 2), p_after=round(mm['progress'], 3), off_after=round(mm['off'], 3))
    rows.append(row)
    print(k, row, flush=True)
ok = [r for r in rows if r['merged'] and r['base']]
cm = np.array([r['merged']['creep_cm'] for r in ok]); cb = np.array([r['base']['creep_cm'] for r in ok])
print('SUMMARY n=%d creep_cm merged median %.2f p90 %.2f max %.2f (>1cm: %d) | base median %.2f p90 %.2f max %.2f (>1cm: %d)' % (
    len(ok), np.median(cm), np.percentile(cm, 90), cm.max(), (cm > 1).sum(), np.median(cb), np.percentile(cb, 90), cb.max(), (cb > 1).sum()))
json.dump(rows, open(__file__.replace('.py', f'_{seed}.json'), 'w'), indent=1)
