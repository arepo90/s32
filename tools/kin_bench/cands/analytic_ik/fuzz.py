"""Robustness fuzz: random/boundary/singular starts, random & extreme twists. Checks finiteness,
limits, velocity, exceptions."""
import sys; sys.path.insert(0, 'bench')
import numpy as np, run
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1] if len(sys.argv) > 1 else 'cands/analytic_ik/solver.py')
rng = np.random.default_rng(123)
phi = 2.9728899506031916
special = [np.zeros(6), kin.lower.copy(), kin.upper.copy(), np.array([0, -1.7, phi, 0, 0, 0]),
           np.array([0.5, -0.74, 1.34, 0, 0.0, 0]), np.array([0, -1.7, 0.969, 1.5708, 0, -1.5708])]
n_bad = 0; worst_v = 0
for ep in range(300):
    q0 = special[ep] if ep < len(special) else rng.uniform(kin.lower, kin.upper)
    if ep >= len(special) and rng.random() < 0.3:
        q0[4] = 0.0
    if ep >= len(special) and rng.random() < 0.2:
        idx = rng.integers(0, 6); q0[idx] = kin.lower[idx] if rng.random() < 0.5 else kin.upper[idx]
    s = mod.make_solver(kin, 0.01); q = q0.copy(); s.reset(q.copy())
    for t in range(150):
        if t % 25 == 0:
            tw = rng.normal(0, 1, 6) * (rng.choice([0.0, 0.1, 1.0, 10.0]))
        try:
            qn = np.asarray(s.step(q.copy(), tw.copy()), float)
        except Exception as e:
            print('EXC', ep, t, repr(e)); n_bad += 1; break
        if not np.all(np.isfinite(qn)) or np.any(qn < kin.lower - 1e-9) or np.any(qn > kin.upper + 1e-9):
            print('BAD', ep, t, qn); n_bad += 1; break
        worst_v = max(worst_v, np.max(np.abs(qn - q)) / 0.01); q = qn
print('bad episodes', n_bad, 'max joint speed', worst_v)
