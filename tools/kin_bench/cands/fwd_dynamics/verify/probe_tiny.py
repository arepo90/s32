import sys, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
kin = ArmKin(); Rw = kin.R_world_base
for which in ['cands/fwd_dynamics/solver.py','cands/fwd_dynamics/solver_pure.py','bench/solvers/dls_baseline.py']:
    m = run.load_solver(os.path.join(ROOT, which))
    for q0name, q0 in [('ZERO', np.zeros(6)), ('J2,J3 at lim + J5=0.3', np.array([0,0,0,0,0.3,0.])), ('J6 at +lim', np.array([0,-1.7,0.969,0,-0.9,1.5708])), ('J1 at +lim', np.array([1.5708,-1.7,0.969,0,-0.9,0.]))]:
        for mag in [1e-6, 0.01, 0.05]:
            s = m.make_solver(kin, 0.01); q = q0.copy(); s.reset(q.copy())
            cmd_w = np.r_[0,0,1.0]*0.15*mag
            tw = np.r_[Rw.T@cmd_w, 0,0,0]
            vpk = 0
            for k in range(200):
                qn = s.step(q.copy(), tw); vpk = max(vpk, np.abs(qn-q).max()/0.01); q = qn
            T0, T1 = kin.fk(q0), kin.fk(q)
            dp = Rw@(T1[:3,3]-T0[:3,3]); from kin import rot_log
            dr = np.linalg.norm(rot_log(T1[:3,:3]@T0[:3,:3].T))
            print(f'{which.split("/")[-1]:18s} {q0name:22s} stick={mag:g} commanded dz={2*0.15*mag*1000:.2f}mm  actual dp_world(mm)={np.round(dp*1000,1)} drot={np.degrees(dr):.1f}deg qd_pk={vpk:.3f} max|dq|={np.abs(q-q0).max():.3f}')
