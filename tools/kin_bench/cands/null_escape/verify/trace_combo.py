import sys, os, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin, rot_log
from scipy.optimize import minimize
kin = ArmKin(); Rw = kin.R_world_base; WT = np.array([1,1,1,.25,.25,.25])
mod = run.load_solver(sys.argv[1])
def axdist(q2, q3, q5=0.0):
    qq = np.array([0, q2, q3, 0, q5, 0.]); fr = kin.frames(qq); z1 = fr[1][0]; p1 = fr[2][0]
    r = kin.wrist_center(qq) - p1; return np.linalg.norm(r - (r @ z1) * z1)
# shoulder-singular curve: for several q3, solve q2
sols = []
for q3 in np.linspace(0.05, 2.9, 15):
    best = min(((axdist(q2, q3), q2) for q2 in np.linspace(-3.14, 0, 600)))
    if best[0] < 2e-3: sols.append((round(q3,3), round(best[1],3), best[0]))
print('shoulder-singular (q3,q2,resid):', sols)
q0 = [float(v) for v in sys.argv[2].split(',')]
z = kin.frames(np.array(q0))[1]; lost = np.cross(z[3], z[4]); 
tw = np.concatenate([Rw.T @ np.array(eval(sys.argv[3])), np.zeros(3)]) if len(sys.argv) > 3 else None
sv = mod.make_solver(kin, 0.01); q = np.array(q0); sv.reset(q)
cmd = np.zeros(6)
for k in range(150):
    tgt = tw
    d = tgt - cmd; n = np.linalg.norm(d); cmd = tgt.copy() if n < 0.015 else cmd + d * 0.015 / n
    qn = sv.step(q.copy(), cmd.copy())
    if k % 10 == 0:
        Ta, Tb = kin.fk(q), kin.fk(qn)
        v = (Tb[:3,3]-Ta[:3,3])/0.01
        s = np.linalg.svd(WT[:,None]*kin.jacobian(qn), compute_uv=False)
        print(k, 'q', np.round(qn,3), 'qd', np.round((qn-q)/0.01,2), 'vEE', np.round(Rw@v,3), 'smin', np.round(s[-2:],4), 'esc', sv.info.get('esc'), 'rho', sv.info.get('rho'), 'sat', sv.info.get('sat'))
    q = qn
