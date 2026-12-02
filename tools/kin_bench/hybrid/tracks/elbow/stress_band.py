"""Sustained outward pushes from random starts (incl. inside the band / far branch): q3 must never cross q3*."""
import sys, os, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
q3s = mod.make_solver(kin, 0.01).elbow_q3 if hasattr(mod.make_solver(kin, 0.01), 'elbow_q3') else 2.97289
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
Rw = kin.R_world_base
bad = 0; worst = 0.0; viol = 0
N = int(os.environ.get('N', 30))
for k in range(N):
    q0 = rng.uniform(kin.lower, kin.upper)
    mode = k % 4
    if mode == 1:
        q0[2] = q3s + rng.uniform(-0.1, 0.1)     # inside the band (resync)
    elif mode == 3:
        q0[2] = q3s + rng.uniform(-0.02, 0.02)   # exact-stretch start (elbow latch)
    elif mode == 2:
        q0[2] = q3s + rng.uniform(-0.3, 0.3)
    side = 1.0 if q0[2] > q3s else -1.0
    T, z, p = kin.frames(q0)
    out = Rw @ (p[4] - p[1]); out /= np.linalg.norm(out)
    d = out + 0.3 * rng.normal(size=3); d /= np.linalg.norm(d)
    w = 0.3 * rng.normal(size=3) * G.WR
    Q, C = G.episode(mod, kin, q0, [(6.0, G.V * d, w), (0.5, G.O, G.O), (4.0, G.V * d, G.O)], params)
    viol += G.violations(kin, Q)
    # crossing: once on a side (after start), never reach the other side of q3*
    cross = np.max(side * (q3s - Q[:, 2]))   # > 0 means crossed
    if side < 0:
        cross = np.max(Q[:, 2] - q3s)
    else:
        cross = np.max(q3s - Q[:, 2])
    worst = max(worst, cross)
    if cross > 0:
        bad += 1
        print('CROSS', k, mode, np.round(q0, 3), 'side', side, 'q3 range', Q[:, 2].min(), Q[:, 2].max())
print('cases', N, 'crossings', bad, 'worst', worst, 'violations', viol)
