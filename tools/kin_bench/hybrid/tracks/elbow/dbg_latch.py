import sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load('solver.py'); s = mod.make_solver(kin, 0.01)
q = np.array([0.0, -2.3, 2.9727, 0.0, 0.0, 0.0]); s.reset(q)
v = np.concatenate([kin.R_world_base.T @ (-0.015 * G.X), np.zeros(3)])
R, pe, z, pj = s.fk.frames(q); J = s.fk.jac(pe, z, pj); S = np.linalg.svd(J * s.Wp[:, None], compute_uv=False)
c = s.Wm * v; ch = c / np.linalg.norm(c); e3 = np.zeros(6); e3[2] = 1
print('S', S, s._probe_side(q, (e3, -e3), ch, S, band=False))
U_,S_,Vt_=np.linalg.svd(J * s.Wp[:, None]); print(Vt_[4], Vt_[5]); s._elbow_latch(q, v, Vt_, S); print('side', s.elbow_side)
