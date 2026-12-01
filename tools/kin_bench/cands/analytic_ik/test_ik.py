"""IK accuracy vs bench kin.fk. Run from scratchpad root: python3 cands/analytic_ik/test_ik.py"""
import sys, os, time
sys.path.insert(0, 'bench'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kin import ArmKin, rot_log
import solver as S

k = ArmKin(); fk = S.FastKin(k); ik = S.SphericalIK(fk, reach_margin=0.0)
rng = np.random.default_rng(0)
e = 0
for q in rng.uniform(k.lower, k.upper, (300, 6)):
    R, p = fk.fk(q.tolist()); T = k.fk(q)
    e = max(e, np.abs(T[:3, :3] - np.array(R).reshape(3, 3)).max(), np.abs(T[:3, 3] - p).max())
print('FastKin vs kin.fk max abs diff', e)
print('phi (stretch q3) =', ik.phi, ' dmax =', ik.dmax)

def run(label, qs, noise):
    pe, oe, qe, ncl, ts = [], [], [], 0, []
    for q in qs:
        T = k.fk(q)
        seed = np.clip(q + rng.normal(0, noise, 6), k.lower, k.upper) if noise else q.copy()
        Rl = T[:3, :3].ravel().tolist(); pl = T[:3, 3].tolist()
        t0 = time.perf_counter(); qi, cl = ik.solve(Rl, pl, seed.tolist()); ts.append(time.perf_counter() - t0)
        ncl += cl
        Ti = k.fk(np.array(qi))
        pe.append(np.linalg.norm(Ti[:3, 3] - T[:3, 3])); oe.append(np.linalg.norm(rot_log(Ti[:3, :3] @ T[:3, :3].T)))
        qe.append(np.max(np.abs(np.array(qi) - q)))
    pe, oe, qe = map(np.array, (pe, oe, qe))
    print(f'{label}: n={len(qs)} pos err max {pe.max():.2e} p99 {np.percentile(pe,99):.2e} | ori err max {oe.max():.2e} p99 {np.percentile(oe,99):.2e} '
          f'| |q_ik - q| p50 {np.median(qe):.1e} p99 {np.percentile(qe,99):.1e} max {qe.max():.1e} | projected {ncl} | {1e6*np.median(ts):.0f} us med, {1e6*np.percentile(ts,99):.0f} us p99')
    return pe, oe, qe

qs = rng.uniform(k.lower, k.upper, (5000, 6))
run('random q, seed = q + N(0,0.02)', qs, 0.02)
run('random q, seed = q (self-consistency)', qs, 0.0)
qz = qs.copy(); qz[:, 4] = 0.0
run('q5 = 0 EXACT singular, seed = q', qz, 0.0)
qb = qs.copy(); qb[:, 4] = rng.choice([-1, 1], len(qb)) * 10 ** rng.uniform(-9, -3, len(qb))
run('|q5| in [1e-9,1e-3], seed = q', qb, 0.0)
run('q = 0 boot pose', np.zeros((1, 6)), 0.0)
