"""Robustness stress: corner starts (exact limits, exact singularities), 5x stick, step commands."""
import sys, os, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
rng = np.random.default_rng(123)
worst = dict(nan=0, lim=0, vel=0, qdd=0.0, ms=0.0, err=0)
starts = [np.zeros(6), kin.lower.copy(), kin.upper.copy(), np.array([0, -1.7, 2.9727, 0, 0, 0]),
          np.array([0, -0.74, 1.34, 0, 0, 0]), np.array([1.5708, -3.14159, 3.49066, 1.5708, 0, -1.5708])]
starts += [np.where(rng.random(6) < 0.5, kin.lower, kin.upper) * rng.choice([1, 0], 6) for _ in range(14)]
for k, q0 in enumerate(starts):
    q0 = np.clip(q0, kin.lower, kin.upper)
    for trial in range(3):
        s = mod.make_solver(kin, 0.01); s.reset(q0.copy()); q = q0.copy(); qdp = np.zeros(6)
        for t in range(400):
            if t % 40 == 0:
                tw = rng.normal(size=6) * np.array([.15, .15, .15, .5, .5, .5]) * (5.0 if trial == 2 else 1.0)
                if trial == 1 and rng.random() < 0.3: tw[:] = 0
            t0 = time.perf_counter()
            try:
                qn = np.asarray(s.step(q.copy(), tw.copy()), float)
            except Exception as e:
                worst['err'] += 1; print('ERR', k, trial, e); break
            worst['ms'] = max(worst['ms'], 1e3 * (time.perf_counter() - t0))
            if not np.all(np.isfinite(qn)): worst['nan'] += 1; break
            qd = (qn - q) / 0.01
            worst['vel'] += int(np.any(np.abs(qd) > 1.02 * 1.5))
            worst['lim'] += int(np.any(qn < kin.lower - 1e-6) or np.any(qn > kin.upper + 1e-6))
            worst['qdd'] = max(worst['qdd'], float(np.max(np.abs(qd - qdp)) / 0.01)); qdp = qd; q = qn
print(worst)
