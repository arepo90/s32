import sys, time, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver('cands/qp_dik/solver.py')
s = mod.make_solver(kin, 0.01)
rng = np.random.default_rng(3)
# FK / Jacobian agreement
e = 0
for _ in range(500):
    q = rng.uniform(kin.lower, kin.upper)
    R, p, z, pj = s.fk.frames(q); J = s.fk.jac(p, z, pj)
    T = kin.fk(q); e = max(e, np.abs(T[:3, :3] - R).max(), np.abs(T[:3, 3] - p).max(), np.abs(kin.jacobian(q) - J).max())
print('fastkin vs kin max err', e)
bad = 0; worst_v = 0; worst_lim = 0; n = 0; ts = []
specials = [np.zeros(6), kin.lower.copy(), kin.upper.copy(), np.array([0, -2.3, 2.9727, 0, 0, 0]),
            np.array([0, -0.74, 1.34, 0, 0, 0]), np.array([0, -1.7, 0.969, 1.5708, 0, -1.5708])]
for trial in range(400):
    if trial < 120:
        q = specials[trial % len(specials)].copy()
    else:
        q = rng.uniform(kin.lower, kin.upper)
        if rng.random() < 0.4: q[4] = 0.0
        if rng.random() < 0.2: q[2] = 2.9727
        k = rng.integers(0, 6)
        if rng.random() < 0.3: q[k] = kin.lower[k] if rng.random() < .5 else kin.upper[k]
    s.reset(q)
    mag = 10 ** rng.uniform(-12, 1.3)
    z = kin.frames(q)[1]; nl = np.cross(z[3], z[4]); nl /= np.linalg.norm(nl)
    tw = rng.normal(size=6) if rng.random() < .5 else np.concatenate([rng.normal(size=3) * 0, nl])
    tw = tw / np.linalg.norm(tw) * mag
    for _ in range(60):
        t0 = time.perf_counter(); qn = s.step(q.copy(), tw); ts.append(time.perf_counter() - t0); n += 1
        if not np.all(np.isfinite(qn)): bad += 1; break
        worst_v = max(worst_v, np.abs(qn - q).max() / 0.01)
        worst_lim = max(worst_lim, (kin.lower - qn).max(), (qn - kin.upper).max())
        if rng.random() < 0.1: tw = -tw
        q = qn
print('steps', n, 'nonfinite', bad, 'max |qd|', worst_v, 'max limit excess', worst_lim)
ts = np.array(ts) * 1e3; print('fuzz timing ms med %.3f p99 %.3f max %.3f' % (np.median(ts), np.percentile(ts, 99), ts.max()))
for tw in (np.array([np.inf, 0, 0, 0, 0, 0]), np.array([1e300, 0, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 0, -np.inf])):
    s.reset(np.zeros(6))
    try:
        print('extreme twist', tw, '->', s.step(np.zeros(6), tw))
    except Exception as ex:
        print('extreme twist', tw, 'raised', type(ex).__name__, ex)
