"""Hygiene checks: NaN/inf twist & q, out-of-range q0 on every joint/side, info(), bounded state, timing."""
import json, os, sys, time, tracemalloc
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
DT = G.DT; vmax = kin.vmax; ok_all = True
def chk(name, cond, extra=''):
    global ok_all
    ok_all &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name, extra)
def run(q0, tw_fn, n, qfn=None):
    s = mod.make_solver(kin, DT, **params); q = np.array(q0, float); s.reset(q.copy()); Q = [q.copy()]; I = []
    for t in range(n):
        qi = q.copy() if qfn is None else qfn(t, q.copy())
        q = np.asarray(s.step(qi, tw_fn(t)), float); Q.append(q.copy()); I.append(s.info())
    return np.array(Q), I, s
Rw = kin.R_world_base
mv = np.concatenate([Rw.T @ (G.V * G.X), np.zeros(3)])
for bad in (np.nan, np.inf, -np.inf, 1e6):
    def tw(t, bad=bad):
        v = mv.copy() * min(1.0, t / 10)
        if 40 <= t < 43: v[1] = bad
        return v
    Q, I, s = run(G.READY, tw, 150)
    qd = np.diff(Q, axis=0) / DT; qdd = np.abs(np.diff(qd, axis=0)) / DT
    chk(f'twist={bad}: finite, no vel step', np.all(np.isfinite(Q)) and qdd.max() <= 20.5 and np.all(np.abs(qd) <= 1.02 * vmax),
        f"qdd_max={qdd.max():.1f} info@41='{I[41]['limiting']}' bad_twist={I[41]['bad_twist']}")
    chk(f'twist={bad}: state clean after', all(np.all(np.isfinite(np.asarray(x))) for x in (s.p_ref, s.R_ref, s.qd_prev, s.q_last)))
# non-finite q input mid-motion for 3 ticks
Q, I, s = run(G.READY, lambda t: mv, 150, qfn=lambda t, q: q * np.nan if 60 <= t < 63 else q)
qd = np.diff(Q, axis=0) / DT; qdd = np.abs(np.diff(qd, axis=0)) / DT
chk('q=nan: finite, accel-limited', np.all(np.isfinite(Q)) and qdd.max() <= 20.5, f"qdd_max={qdd.max():.1f} info@61='{I[61]['limiting']}'")
# reset with NaN
s = mod.make_solver(kin, DT, **params); s.reset(np.array([np.nan, -1.7, 0.969, 0, -0.9, 0]))
q = np.asarray(s.step(np.array([0, -1.7, 0.969, 0, -0.9, 0.0]), mv), float)
chk('reset(nan) survives', np.all(np.isfinite(q)) and np.all(np.isfinite(s.p_ref)))
# out-of-range q0, every joint, both sides, 0.05 and 0.3 rad out, with a command and released
worst = []
for j in range(6):
    for side in (-1, 1):
        for exc in (0.05, 0.3):
            for cmd in (mv, np.zeros(6)):
                q0 = np.array(G.READY, float)
                q0[j] = (kin.upper[j] if side > 0 else kin.lower[j]) + side * exc
                Q, I, s = run(q0, lambda t: cmd, 200)
                qd = np.diff(Q, axis=0) / DT; qdd = np.abs(np.diff(np.vstack([np.zeros(6), qd]), axis=0)) / DT
                inside = np.all(Q[-1] <= kin.upper + 1e-6) and np.all(Q[-1] >= kin.lower - 1e-6)
                outside = (Q[:-1, j] - (kin.upper[j] if side > 0 else kin.lower[j])) * side > 1e-9
                further = bool(np.any(((Q[1:, j] - Q[:-1, j]) * side > 1e-9) & outside))
                worst.append((j, side, exc, bool(np.all(np.isfinite(Q))), inside, bool(np.all(np.abs(qd) <= 1.02 * vmax)),
                              float(qdd.max()), further, I[0]['limiting']))
bad = [w for w in worst if not (w[3] and w[4] and w[5] and w[6] <= 20.5 and not w[7])]
chk('oor q0 x24: inside after 2 s, no further-out step, |qd|<=vmax, qdd<=20', not bad, f'{bad[:3]}')
print('  example info at oor start:', worst[2][-1])
# bounded state + timing over a long random run
rng = np.random.default_rng(3)
s = mod.make_solver(kin, DT, **params); q = np.array(G.READY, float); s.reset(q.copy())
ts = np.zeros(11000); ti = np.zeros(11000); tracemalloc.start(); m0 = None
for t in range(11000):
    if t % 150 == 0: tgt = np.concatenate([rng.uniform(-1, 1, 3) * G.V, rng.uniform(-1, 1, 3) * G.WR]) * (rng.random() > 0.2)
    t0 = time.perf_counter(); q = np.asarray(s.step(q.copy(), tgt), float); ts[t] = time.perf_counter() - t0
    t0 = time.perf_counter(); s.info(); ti[t] = time.perf_counter() - t0
    if t == 1000: m0 = tracemalloc.get_traced_memory()[0]
    if t == 6000: mh = tracemalloc.get_traced_memory()[0]
m1 = tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
sizes = {k: len(v) for k, v in vars(s).items() if isinstance(v, (list, dict, tuple))}
chk('bounded memory', (m1 - mh) < 0.5 * (mh - m0) + 50_000, f'growth 1k-6k {mh - m0} B, 6k-11k {m1 - mh} B, containers {sizes}')
print(f'  step p50 {1e3*np.median(ts):.2f} ms p99 {1e3*np.percentile(ts, 99):.2f} ms; info p99 {1e3*np.percentile(ti, 99):.3f} ms')
print('ALL OK' if ok_all else 'SOME FAILED')
