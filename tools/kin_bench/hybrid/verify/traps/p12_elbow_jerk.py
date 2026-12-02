"""P12: J3 acceleration spikes from the elbow_cross gate re-arming the stretched-elbow wall while J3 approaches fast.
Random poses near stretch (q3 in [q3*-0.6, q3*+0.02]) x random stick sequences (3 segments of 0.3-0.8 s, ramped like the
node). Counts episodes whose peak |qdd| exceeds 30 rad/s^2 (bench 'jerky' threshold), merged vs merged(elbow_cross off) vs base.
usage: p12_elbow_jerk.py N SEED"""
import json
import sys
import numpy as np
from common import load, kin, gates, MERGED, BASE, met, viol

Q3S = 2.97289
n, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
mods = [('merged', load(MERGED), {}), ('noX', load(MERGED), {'elbow_cross': False}), ('base', load(BASE), {})]
rows = []
for k in range(n):
    q0 = rng.uniform(kin.lower + 0.1, kin.upper - 0.1)
    q0[2] = rng.uniform(Q3S - 0.6, Q3S + 0.02) if k % 4 else Q3S
    segs = []
    for _ in range(3):
        v = rng.normal(size=3)
        v *= 0.15 / np.linalg.norm(v)
        w = rng.normal(size=3) * (rng.random() < 0.3)
        w *= 0.5 / max(np.linalg.norm(w), 1e-9) if np.any(w) else 0
        segs.append((float(rng.uniform(0.3, 0.8)), v, w))
    segs.append((0.5, np.zeros(3), np.zeros(3)))
    row = dict(k=k, q0=np.round(q0, 3).tolist())
    for tag, mod, p in mods:
        Q, C = gates.episode(mod, kin, q0, segs, p)
        qd = np.diff(Q, axis=0) / 0.01
        qdd = np.abs(np.diff(qd, axis=0)) / 0.01
        j = np.unravel_index(np.argmax(qdd), qdd.shape)
        row[tag] = dict(qdd=round(float(qdd.max()), 1), joint=int(j[1]) + 1, tick=int(j[0]),
                        p=round(met(Q, C)['progress'], 3), viol=viol(Q))
    rows.append(row)
    if row['merged']['qdd'] > 30 or row['base']['qdd'] > 30 or row['merged']['viol']:
        print(k, row, flush=True)
A = np.array([[r[t]['qdd'] for t in ('merged', 'noX', 'base')] for r in rows])
P = np.array([[r[t]['p'] for t in ('merged', 'noX', 'base')] for r in rows])
print('SUMMARY n=%d  qdd>30: merged %d noX %d base %d | max merged %.0f noX %.0f base %.0f | prog merged %.3f noX %.3f base %.3f' % (
    n, *(A > 30).sum(0), *A.max(0), *P.mean(0)))
json.dump(rows, open(__file__.replace('.py', f'_{seed}.json'), 'w'), indent=1)
