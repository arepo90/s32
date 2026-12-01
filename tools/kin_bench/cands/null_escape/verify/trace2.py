import sys, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
kin = ArmKin(); Rw = kin.R_world_base; WT = np.array([1,1,1,.25,.25,.25])
mod = run.load_solver(sys.argv[1])
q0 = [float(v) for v in sys.argv[2].split(',')]
sched = eval(sys.argv[3])  # list of (dur, [vx,vy,vz] world)
every = int(sys.argv[4]) if len(sys.argv) > 4 else 20
sv = mod.make_solver(kin, 0.01); q = np.array(q0); sv.reset(q); cmd = np.zeros(6); k = 0
for dur, v in sched:
    tgt = np.concatenate([Rw.T @ np.array(v, float), np.zeros(3)])
    for _ in range(int(dur*100)):
        d = tgt - cmd; n = np.linalg.norm(d); cmd = tgt.copy() if n < 0.015 else cmd + d*0.015/n
        sv.info = {}
        qn = sv.step(q.copy(), cmd.copy())
        if k % every == 0:
            v_ = Rw @ (kin.fk(qn)[:3,3]-kin.fk(q)[:3,3])/0.01
            s = np.linalg.svd(WT[:,None]*kin.jacobian(qn), compute_uv=False)
            print(k, 'cmd', np.round(Rw@cmd[:3],3), 'q', np.round(qn,3), 'qd', np.round((qn-q)/0.01,2), 'vEE', np.round(v_,3), 's', np.round(s[-2:],3), 'esc', sv.info.get('esc'), 'rho', sv.info.get('rho'), 'sat', sv.info.get('sat'), 'uni_w', None if sv.info.get('uni_w') is None else round(sv.info['uni_w'],2))
        q = qn; k += 1
