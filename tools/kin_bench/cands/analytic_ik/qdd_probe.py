import sys; sys.path.insert(0,'bench')
import numpy as np, run, scenarios
from kin import ArmKin
kin=ArmKin(); mod=run.load_solver(sys.argv[2] if len(sys.argv)>2 else 'cands/analytic_ik/solver.py')
sc=scenarios.build(kin)[sys.argv[1]]
s=mod.make_solver(kin,run.DT); q=np.array(sc['q0'],float); s.reset(q.copy()); cmd=np.zeros(6); qdp=np.zeros(6); t=0
Rw=kin.R_world_base
for dur,vw,ww in sc['segs']:
    tgt=np.concatenate([Rw.T@vw,Rw.T@ww])
    for _ in range(int(round(dur/run.DT))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],run.A_LIN),run.ramp(cmd[3:],tgt[3:],run.A_ANG)])
        qn=s.step(q.copy(),cmd.copy()); qd=(qn-q)/run.DT; a=np.abs(qd-qdp)/run.DT
        if a.max()>26: print(f't={t:.2f} qdd={a.max():.1f} joint={a.argmax()} qd_prev={np.round(qdp,3)} qd={np.round(qd,3)} q={np.round(qn,4)}')
        qdp=qd; q=qn; t+=run.DT
