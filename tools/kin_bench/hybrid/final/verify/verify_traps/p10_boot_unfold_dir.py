"""P10: boot-corner unfold side effects. Random configs in the stowed corner (J2 in [-0.3,0], J3 in [0,0.3]),
18 commands, 2 s push. Measures world-frame tool displacement ORTHOGONAL to the command, esp. downward (-z world),
merged vs base vs merged(boot_unfold off). usage: p10_boot_unfold_dir.py N SEED"""
import json
import sys
import numpy as np
from common import load, kin, gates, MERGED, BASE, met
import trapfind as tf

n, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
mods = [('merged', load(MERGED), {}), ('nobu', load(MERGED), {'boot_unfold': False}), ('base', load(BASE), {})]
rows = []
for k in range(n):
    q0 = rng.uniform(kin.lower, kin.upper)
    q0[1] = rng.uniform(-0.3, 0.0)
    q0[2] = rng.uniform(0.0, 0.3)
    if k == 0:
        q0 = np.zeros(6)
    for cn in tf.CMD_NAMES:
        v, w = tf.command_world(kin, q0, cn)
        vhat = v / max(np.linalg.norm(v), 1e-9)
        row = dict(k=k, cmd=cn, q0=np.round(q0, 3).tolist())
        for tag, mod, p in mods:
            Q, C = gates.episode(mod, kin, q0, [(2.0, v, w), (0.5, 0 * v, 0 * w)], p)
            P = np.array([kin.R_world_base @ kin.fk(q)[:3, 3] for q in Q[::10]])
            D = P - P[0]
            if np.linalg.norm(v) > 0:
                Dperp = D - np.outer(D @ vhat, vhat)
            else:
                Dperp = D
            mm = met(Q, C)
            row[tag] = dict(p=round(mm['progress'], 3), off=round(mm['off'], 3),
                            down_cm=round(float(-min(0.0, (Dperp[:, 2]).min())) * 100, 1),
                            perp_cm=round(float(np.linalg.norm(Dperp, axis=1).max()) * 100, 1))
        rows.append(row)
        a, b = row['merged'], row['base']
        fl = ''
        if a['down_cm'] > b['down_cm'] + 3:
            fl += ' DOWN'
        if a['perp_cm'] > b['perp_cm'] + 5:
            fl += ' SIDE'
        if fl:
            print(k, cn, row['q0'], {t: row[t] for t in ('merged', 'nobu', 'base')}, fl, flush=True)
M = np.array([[r['merged']['p'], r['nobu']['p'], r['base']['p'], r['merged']['perp_cm'], r['nobu']['perp_cm'],
               r['base']['perp_cm'], r['merged']['down_cm'], r['base']['down_cm']] for r in rows])
print('SUMMARY n=%d prog merged %.3f nobu %.3f base %.3f | perp_cm mean merged %.1f nobu %.1f base %.1f | '
      'down>3cm merged %d base %d | max down merged %.1f base %.1f' % (
          len(rows), *M[:, :6].mean(0), (M[:, 6] > 3).sum(), (M[:, 7] > 3).sum(), M[:, 6].max(), M[:, 7].max()))
json.dump(rows, open(__file__.replace('.py', f'_{seed}.json'), 'w'), indent=1)
