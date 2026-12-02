"""Shoulder-axis set: random poses with the wrist centre exactly on the J1 axis (random q1, wrist),
lateral / radial / mixed commands, 1.5 s. Usage: sh_set.py solver.py '{params}' [N] -> mean/min progress."""
import os, sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
N = int(sys.argv[3]) if len(sys.argv) > 3 else 24
rng = np.random.default_rng(3)
def rho_s(q):
    T, z, p = kin.frames(q); a1 = z[0]; dv = p[4] - p[0]; rv = dv - (dv @ a1) * a1
    er = np.cross(z[1], a1); er /= np.linalg.norm(er); return rv @ er, z, p
res = []
k = 0
while len(res) < N:
    q = rng.uniform(kin.lower, kin.upper); q[1] = rng.uniform(-2.2, -0.3)
    if k % 3 == 0: q[4] = 0.0
    k += 1
    # find q3 in (0.2, q3*-0.15) with rho_s = 0
    xs = np.linspace(0.2, 2.82, 60); f = [rho_s(np.r_[q[:2], x, q[3:]])[0] for x in xs]
    idx = [i for i in range(59) if f[i] * f[i + 1] < 0]
    if not idx: continue
    a, b = xs[idx[0]], xs[idx[0] + 1]
    for _ in range(50):
        m = 0.5 * (a + b)
        if rho_s(np.r_[q[:2], a, q[3:]])[0] * rho_s(np.r_[q[:2], m, q[3:]])[0] <= 0: b = m
        else: a = m
    q[2] = 0.5 * (a + b)
    _, z, p = rho_s(q)
    el_w = kin.R_world_base @ np.cross(z[0], np.cross(z[1], z[0]) / np.linalg.norm(np.cross(z[1], z[0])))
    er_w = kin.R_world_base @ (np.cross(z[1], z[0]) / np.linalg.norm(np.cross(z[1], z[0])))
    for kind in ('lat+', 'lat-', 'mix', 'rand'):
        if kind == 'lat+': d = el_w
        elif kind == 'lat-': d = -el_w
        elif kind == 'mix': d = el_w * rng.choice([-1, 1]) + 0.4 * er_w * rng.choice([-1, 1])
        else: d = rng.normal(size=3)
        d = d / np.linalg.norm(d)
        if os.environ.get('CASE') and int(os.environ['CASE']) == len(res):
            print('CASE', len(res), kind, 'q0', list(np.round(q, 6)), 'v', list(np.round(G.V * d, 6)))
        Q, C = G.episode(mod, kin, q, [(1.5, G.V * d, G.O)], params)
        res.append((kind, G.metrics(kin, Q, C)['progress'], G.violations(kin, Q)))
P = np.array([r[1] for r in res])
print('n %d mean %.3f min %.3f p10 %.3f viol %d  lat %.3f mix %.3f rand %.3f' % (len(P), P.mean(), P.min(), np.percentile(P, 10), sum(r[2] for r in res),
      np.mean([r[1] for r in res if r[0].startswith('lat')]), np.mean([r[1] for r in res if r[0] == 'mix']), np.mean([r[1] for r in res if r[0] == 'rand'])))
np.save(sys.argv[4] if len(sys.argv) > 4 else '/dev/null', P) if len(sys.argv) > 4 else None
