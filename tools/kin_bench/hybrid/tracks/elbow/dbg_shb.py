import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load('solver.py'); s = mod.make_solver(kin, 0.01)
q = np.array([0.4, -0.682207, 1.34, 0.3, 0.6, 0]); s.reset(q)
v = np.concatenate([kin.R_world_base.T @ (G.V * G.Y), np.zeros(3)]) * 0.2
R, pe, z, pj = s.fk.frames(q)
rho_s, rho, er, el, Jwc = s._shoulder_geom(z, pj)
print('rho_s', rho_s, 'vl', v[:3] @ el, 'J1 tool lever', np.cross(z[0], pe - pj[0]) @ v[:3] / np.linalg.norm(v))
c23 = np.linalg.lstsq(Jwc[:, 1:3], er, rcond=None)[0]
for sg in (1, -1):
    dd = np.zeros(6); dd[1:3] = sg * c23; dd /= np.linalg.norm(dd)
    Rp, pp, zp, pjp = s.fk.frames(q + 0.1 * dd)
    rs = s._shoulder_geom(zp, pjp)[0]
    print(sg, 'dd', np.round(dd, 3), 'rho_s after', rs, 'lever', np.cross(zp[0], pp - pjp[0]) @ v[:3] / np.linalg.norm(v))
for t in range(40):
    q = s.step(q, v * min(1, (t + 1) / 10))
    if t % 5 == 0: print(t, 'side', s.sh_side, 'sh', round(s.info['sh'], 3), np.round(q, 3))
s.reset(np.array([0.4, -0.682207, 1.34, 0.3, 0.6, 0]))
orig = s._probe_side
def wrap(*a, **k):
    r = orig(*a, **k); S = a[3]; print('probe S', np.round(S, 4), '->', r); return r
s._probe_side = wrap
q = np.array([0.4, -0.682207, 1.34, 0.3, 0.6, 0])
for t in range(10):
    q = s.step(q, v * min(1, (t + 1) / 10))
