"""Exact-stretch / exact-shoulder starts: progress per command, base vs this solver, plus step timing."""
import sys, time, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin()
mods = {n: G.load(p) for n, p in (('base', '../../cands/qp_dik/solver.py'), ('elbow', 'solver.py'))}
s = mods['elbow'].make_solver(kin, 0.01); print('q3*', s.elbow_q3)
q3s = s.elbow_q3
R = G.READY.copy()
starts = {'stretch': np.array([0.3, -1.2, q3s, 0.2, 0.5, 0.1]), 'stretch_w0': np.array([0.0, -1.0, q3s, 0, 0, 0]),
          'stretch_m': np.array([0.3, -1.2, q3s - 0.01, 0.2, 0.5, 0.1]), 'stretch_p': np.array([0.3, -1.2, q3s + 0.01, 0.2, 0.5, 0.1]),
          'shoulder_w': np.array([0.0, -0.682207, 1.34, 0, 0, 0]), 'shoulder_b': np.array([0.4, -0.682207, 1.34, 0.3, 0.6, 0])}
cmds = {}
for i, ax in enumerate('xyz'):
    for sg in (1, -1):
        e = np.zeros(3); e[i] = sg
        cmds[('+' if sg > 0 else '-') + ax] = (G.V * e, G.O)
        cmds[('+' if sg > 0 else '-') + 'r' + ax] = (G.O, G.WR * e)
for sn, q0 in starts.items():
    row = {}
    for n, m in mods.items():
        ps = []
        for cn, (v, w) in cmds.items():
            Q, C = G.episode(m, kin, q0, [(1.5, v, w)], {})
            ps.append(G.metrics(kin, Q, C)['progress'])
        row[n] = ps
    print('%-11s base %.3f  elbow %.3f   min %.2f/%.2f' % (sn, np.mean(row['base']), np.mean(row['elbow']), min(row['base']), min(row['elbow'])))
    print('   ', ' '.join('%s:%.2f/%.2f' % (c, a, b) for c, a, b in zip(cmds, row['base'], row['elbow'])))
# timing
m = mods['elbow']; sv = m.make_solver(kin, 0.01); rng = np.random.default_rng(1); ts = []
for q0 in [starts['shoulder_w'], starts['stretch'], R]:
    q = q0.copy(); sv.reset(q)
    for k in range(300):
        tw = np.concatenate([rng.normal(size=3) * 0.1, rng.normal(size=3) * 0.5]) if k % 100 else np.zeros(6)
        t = time.perf_counter(); q = sv.step(q, tw); ts.append(time.perf_counter() - t)
print('step ms p50 %.2f p99 %.2f max %.2f' % tuple(1e3 * np.percentile(ts, [50, 99, 100])))
