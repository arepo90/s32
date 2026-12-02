"""P7: new random-stick sweeps from fixed starts (q=0 boot, READY) and random q0, driven like the node
(release -> 0.5 s zero twist -> hold + reset(q)). Merged vs base, per episode.
usage: p7_sweep_fixed.py START N SEED0 [DUR]   START in {zero, ready, rand}"""
import json
import sys
import numpy as np
from common import load, node_episode, kin, met, viol, MERGED, BASE, qdd_peak, READY
import scenarios

start, n, seed0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dur = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
mods = {'merged': load(MERGED), 'base': load(BASE)}
rng = np.random.default_rng(seed0)
rows = []
for i in range(n):
    seed = seed0 * 1000 + i
    q0 = {'zero': np.zeros(6), 'ready': np.array(READY)}.get(start)
    if q0 is None:
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    segs = scenarios.random_segs(seed, dur, 1.0) + [(0.6, np.zeros(3), np.zeros(3))]
    row = dict(i=i, seed=seed, q0=[round(float(x), 4) for x in q0])
    for k, m in mods.items():
        Q, C = node_episode(m, q0, segs)
        mm = met(Q, C)
        # stuck fraction over commanded ticks
        row[k] = dict(p=round(mm['progress'], 3), off=round(mm['off'], 3), whip=round(mm['whip'], 1),
                      qdd=round(qdd_peak(Q), 1), viol=viol(Q))
    d = row['merged']['p'] - row['base']['p']
    row['d'] = round(d, 3)
    rows.append(row)
    fl = ' REGRESS' if d < -0.1 else (' GAIN' if d > 0.1 else '')
    if row['merged']['viol'] or row['merged']['qdd'] > 30:
        fl += ' WILD'
    print(f"{start} {i:3d} seed={seed} merged={row['merged']} base={row['base']}{fl}", flush=True)
P = np.array([[r['merged']['p'], r['base']['p']] for r in rows])
summ = dict(start=start, n=n, seed0=seed0, merged_mean=round(float(P[:, 0].mean()), 4),
            base_mean=round(float(P[:, 1].mean()), 4), n_regress=int(np.sum(P[:, 0] < P[:, 1] - 0.1)),
            n_gain=int(np.sum(P[:, 0] > P[:, 1] + 0.1)),
            merged_viol=int(sum(r['merged']['viol'] for r in rows)),
            merged_qdd_max=max(r['merged']['qdd'] for r in rows), base_qdd_max=max(r['base']['qdd'] for r in rows),
            merged_whip_max=max(r['merged']['whip'] for r in rows), base_whip_max=max(r['base']['whip'] for r in rows))
print('SUMMARY', summ)
json.dump(dict(summary=summ, rows=rows), open(__file__.replace('.py', f'_{start}_{seed0}.json'), 'w'), indent=1)
