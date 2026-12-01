import sys, os, numpy as np
sys.path.insert(0,'bench'); sys.path.insert(0,'holdout')
import run, importlib.util
from kin import ArmKin, rot_log
kin=ArmKin()
spec=importlib.util.spec_from_file_location('h','holdout/holdout_scenarios.py'); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
sc=h.build(kin)['random_holdout_boot']
SOLVER=sys.argv[1]
mod=run.load_solver(SOLVER)
s=mod.make_solver(kin,0.01); q=np.zeros(6); s.reset(q.copy()); cmd=np.zeros(6); Rw=kin.R_world_base
WT=np.diag([1,1,1,.25,.25,.25])
for si,(dur,vw,ww) in enumerate(sc['segs'][:12]):
    tgt=np.concatenate([Rw.T@vw,Rw.T@ww]); A=0;C=0;O=0
    for k in range(int(round(dur/0.01))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        qn=s.step(q.copy(),cmd.copy())
        Ta,Tb=kin.fk(q),kin.fk(qn)
        xa=WT@np.concatenate([(Tb[:3,3]-Ta[:3,3]),rot_log(Tb[:3,:3]@Ta[:3,:3].T)])
        c=WT@cmd*0.01; nc=np.linalg.norm(c)
        if nc>1e-4: ch=c/nc; al=xa@ch; A+=al; C+=nc; O+=np.linalg.norm(xa-al*ch)
        q=qn
    sv=np.linalg.svd(WT@kin.jacobian(q),compute_uv=False)
    print(si, 'cmd v',np.round(vw,3),'w',np.round(ww,2), f'prog {A/max(C,1e-9):.2f} off {O/max(C,1e-9):.2f}', 'q',np.round(q,2),'smin %.3f'%sv[-1], 'atlim',np.flatnonzero((q<kin.lower+1e-3)|(q>kin.upper-1e-3)))
