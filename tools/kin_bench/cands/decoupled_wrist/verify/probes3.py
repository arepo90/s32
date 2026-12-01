"""freeze width near elbow stretch q3* (verifier)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), 'bench'))
import run
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver('cands/decoupled_wrist/solver.py')
s0 = mod.make_solver(kin, 0.01); print('q3* =', s0.q3s)
for q3 in [2.955, 2.96, 2.965, 2.968, 2.970, 2.971, 2.972, 2.9727, 2.9729, 2.974, 2.976, 2.98]:
    q0 = np.array([0.0, -2.0, q3, 0.0, -0.9, 0.0])
    _, z, p = kin.frames(q0)
    rad = (p[4] - p[1]) / np.linalg.norm(p[4] - p[1])
    tw = np.concatenate([-0.15 * rad, np.zeros(3)])
    s = mod.make_solver(kin, 0.01); s.reset(q0.copy()); q = q0.copy()
    for k in range(300):
        q = s.step(q.copy(), tw)
    d = np.linalg.norm(kin.wrist_center(q) - kin.wrist_center(q0)) if hasattr(kin, 'wrist_center') else 0
    sv = np.linalg.svd(np.diag([1,1,1,.25,.25,.25]) @ kin.jacobian(q0), compute_uv=False)[-1]
    print(f'q3={q3:.4f} (q3*-q3={s0.q3s-q3:+.4f}) wsig_min={sv:.1e}: after 3 s inward, |dq|max={np.abs(q-q0).max():.3f}, q3={q[2]:.3f}')
