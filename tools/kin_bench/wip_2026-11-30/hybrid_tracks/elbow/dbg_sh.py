import sys, os, json, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load('solver.py'); s = mod.make_solver(kin, 0.01)
cs = json.load(open('../../trap/cases.json')); cc = cs['cases'][int(sys.argv[1])]
q = np.array(cs['configs'][cc['cfg']]['q0']); s.reset(q)
v = np.concatenate([kin.R_world_base.T @ np.array(cc['v_world']), kin.R_world_base.T @ np.array(cc['w_world'])]) * 0.1
R, pe, z, pj = s.fk.frames(q); J = s.fk.jac(pe, z, pj); S = np.linalg.svd(J * s.Wp[:, None], compute_uv=False)
rho_s, rho, er, el, Jwc = s._shoulder_geom(z, pj)
wc = pj[4]; v_wc = v[:3]
print('rho_s', rho_s, 'rho', rho, 'v_wc.er', v_wc @ er, 'v_wc.el', v_wc @ el, 'S', np.round(S, 4))
orig = s._probe_side
def wrap(*a, **k):
    r = orig(*a, **k); print('probe ds', np.round(a[1][0], 3), np.round(a[1][1], 3), '->', r); return r
s._probe_side = wrap
H = np.eye(8); g = np.zeros(8)
print('bias', s._shoulder_bias(q, z, pj, pe, J, v, S, H, g), 'side', s.sh_side)
