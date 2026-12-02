import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load("solver.py"); s = mod.make_solver(kin, 0.01); ORIG = s._probe_side
q3s = s.elbow_q3
for dq in (-0.015, -0.005, 0.0, 0.005, 0.01, 0.015):
    q = np.array([0.3, -1.2, q3s + dq, 0.2, 0.5, 0.1]); s.reset(q)
    v = np.concatenate([kin.R_world_base.T @ (-G.V * G.Z), np.zeros(3)]) * 0.03
    R, pe, z, pj = s.fk.frames(q); J = s.fk.jac(pe, z, pj); U, S, Vt = np.linalg.svd(J * s.Wp[:, None])
    orig = ORIG; out = {}
    def wrap(*a, **k):
        r = orig(*a, **k); out['r'] = r; out['d'] = a[1][0]; return r
    s._probe_side = wrap
    s._elbow_latch(q, v, Vt, S)
    print('dq %+.3f S %s side %+.0f d %s probe %s' % (dq, np.round(S[-2:], 4), s.elbow_side, np.round(out.get('d', []), 2), out.get('r')))
