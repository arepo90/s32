"""Check the in-file active-set box-QP against scipy lsq_linear (BVLS) on random problems."""
import sys, os, time
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import box_lsq

rng = np.random.default_rng(1)
worst = 0
t1 = t2 = 0
for trial in range(3000):
    m, n = rng.integers(12, 26), 12
    A = rng.standard_normal((m, n)) * rng.uniform(0.01, 100, size=n)
    if trial % 3 == 0:
        A[:, 3] = A[:, 5] * 0.999999  # near rank-deficient
    b = rng.standard_normal(m) * 10
    lb = -rng.uniform(0, 1, n)
    ub = rng.uniform(0, 1, n)
    if trial % 5 == 0:
        lb[2] = ub[2] = 0.0
    t = time.perf_counter(); x1 = box_lsq(A, b, lb, ub); t1 += time.perf_counter() - t
    t = time.perf_counter(); x2 = lsq_linear(A, b, bounds=(lb, np.maximum(ub, lb + 1e-15)), method='bvls', tol=1e-12).x; t2 += time.perf_counter() - t
    f1 = np.sum((A @ x1 - b) ** 2); f2 = np.sum((A @ x2 - b) ** 2)
    worst = max(worst, (f1 - f2) / max(f2, 1e-9))
    assert np.all(x1 >= lb - 1e-12) and np.all(x1 <= ub + 1e-12)
print('worst rel objective excess', worst, 'time ours/scipy ms', 1e3 * t1 / 3000, 1e3 * t2 / 3000)
