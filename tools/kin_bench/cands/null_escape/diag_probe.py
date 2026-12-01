import sys; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, scenarios, solver as S
from kin import ArmKin
k=ArmKin(); scs=scenarios.build(k)
name=sys.argv[1]; nt=int(sys.argv[2]) if len(sys.argv)>2 else 40
sc=scs[name]; q=np.array(sc['q0'],float)
sol=S.make_solver(k,0.01); sol.reset(q)
orig=sol._probe
def probe(q_,v,ch,R0,p0,F0):
    d,w=orig(q_,v,ch,R0,p0,F0); print('   probe v',np.round(v,3),'->',None if d is None else np.round(d,3),'w',round(w,3),'F0',round(F0,4)); return d,w
sol._probe=probe
Rw=k.R_world_base; cmd=np.zeros(6)
import run
for si,(dur,vw,ww) in enumerate(sc['segs']):
    tgt=np.concatenate([Rw.T@vw,Rw.T@ww])
    for t in range(int(round(dur/0.01))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        if t%int(sys.argv[3] if len(sys.argv)>3 else 10)==0: print(si,t,'q',np.round(q,3),'S',np.round(np.linalg.svd(np.diag([1,1,1,.25,.25,.25])@k.jacobian(q),compute_uv=False),3), 'rho',sol.info.get('rho'))
        q=sol.step(q,cmd)
        if t>nt: break
    break
