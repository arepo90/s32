import sys, os, numpy as np
SP='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,SP+'/bench')
from kin import ArmKin, rot_log
import run as br, scenarios
np.set_printoptions(precision=3,suppress=True,linewidth=220)
kin=ArmKin(); sc=scenarios.build(kin)[sys.argv[1]]
every=int(sys.argv[3]) if len(sys.argv)>3 else 10
mod=br.load_solver(sys.argv[2]); s=mod.make_solver(kin,0.01); q=np.array(sc['q0'],float); s.reset(q.copy())
Rw=kin.R_world_base; cmd=np.zeros(6); t=0
WT=np.diag([1,1,1,.25,.25,.25])
for dur,vw,ww in sc['segs']:
    tgt=np.concatenate([Rw.T@vw,Rw.T@ww])
    for _ in range(int(round(dur/0.01))):
        cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
        qn=np.asarray(s.step(q.copy(),cmd.copy()),float)
        Ta,Tb=kin.fk(q),kin.fk(qn); xa=WT@np.concatenate([Tb[:3,3]-Ta[:3,3],rot_log(Tb[:3,:3]@Ta[:3,:3].T)]); wc=WT@cmd*0.01; nc=np.linalg.norm(wc)
        al=xa@wc/nc if nc>1e-12 else 0; off=np.linalg.norm(xa-al*wc/nc) if nc>1e-12 else np.linalg.norm(xa)
        if t%every==0 or (nc>1e-12 and nc<0.0045): print(f't={t:3d} nc={nc:.4f} al={al:+.5f} off={off:.5f} q={qn} {getattr(s,"dbg",{})}')
        q=qn; t+=1
print(getattr(s,'stats',None))
