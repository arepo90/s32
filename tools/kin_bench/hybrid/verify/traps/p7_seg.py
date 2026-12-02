"""Per-segment breakdown of a p7 episode. usage: p7_seg.py SEED [zero|ready] [params]"""
import sys, json
import numpy as np
from common import load, node_episode, met, MERGED, BASE, READY
import scenarios
seed = int(sys.argv[1]); q0 = np.zeros(6) if (len(sys.argv) < 3 or sys.argv[2] == 'zero') else np.array(READY)
p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
segs = scenarios.random_segs(seed, 8.0, 1.0) + [(0.6, np.zeros(3), np.zeros(3))]
res = {}
for tag, path, pp in (('merged', MERGED, p), ('base', BASE, {})):
    Q, C = node_episode(load(path), q0, segs, pp)
    t = 0; out = []
    for d, v, w in segs:
        n = int(round(d * 100)); mm = met(Q, C, slice(t, t + n))
        out.append((round(d, 2), np.round(v, 3).tolist(), np.round(w, 2).tolist(), None if mm['progress'] is None else round(mm['progress'], 2), None if mm['off'] is None else round(mm['off'], 2), np.round(Q[t + n], 2).tolist()))
        t += n
    res[tag] = out
for i in range(len(segs)):
    print(i, res['merged'][i][:3], 'merged p/off', res['merged'][i][3:5], 'base', res['base'][i][3:5], '\n    qm', res['merged'][i][5], '\n    qb', res['base'][i][5])
