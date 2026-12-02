"""Trace p12 episode K (seed S): J3 rate, band state (_elbow_on, elbow_side) around the qdd spike."""
import sys
import numpy as np
from common import load, kin, gates, MERGED
Q3S = 2.97289
K, S = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(S)
for k in range(K + 1):
    q0 = rng.uniform(kin.lower + 0.1, kin.upper - 0.1)
    q0[2] = rng.uniform(Q3S - 0.6, Q3S + 0.02) if k % 4 else Q3S
    segs = []
    for _ in range(3):
        v = rng.normal(size=3); v *= 0.15 / np.linalg.norm(v)
        w = rng.normal(size=3) * (rng.random() < 0.3)
        w *= 0.5 / max(np.linalg.norm(w), 1e-9) if np.any(w) else 0
        segs.append((float(rng.uniform(0.3, 0.8)), v, w))
segs.append((0.5, np.zeros(3), np.zeros(3)))
print('q0', np.round(q0, 3).tolist(), 'segs', [(round(d, 2), np.round(v, 3).tolist(), np.round(w, 2).tolist()) for d, v, w in segs])
mod = load(MERGED); s = mod.make_solver(kin, 0.01); q = q0.copy(); s.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); qp = q.copy(); qdp = np.zeros(6); t = 0
for d, v, w in segs:
    tgt = np.concatenate([Rw.T @ v, Rw.T @ w])
    for _ in range(int(round(d / 0.01))):
        cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)])
        on_before = s._elbow_on
        qn = np.asarray(s.step(q.copy(), cmd if np.any(cmd) else np.zeros(6)))
        qd = (qn - q) / 0.01; a = np.abs(qd - qdp) / 0.01
        if a.max() > 30 or (t % 10 == 0 and abs(q[2] - Q3S) < 0.3):
            print(t, 'q3=%.4f gap=%.4f qd3=%.3f qdd_max=%.0f(J%d) elbow_on=%s side=%+.0f' % (q[2], q[2] - Q3S, qd[2], a.max(), np.argmax(a) + 1, s._elbow_on, s.elbow_side))
        q, qdp, t = qn, qd, t + 1
