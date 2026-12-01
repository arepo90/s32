import sys; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, run, scenarios
from kin import ArmKin
import solver as S
k=ArmKin(); ep=int(sys.argv[1])
rng=np.random.default_rng(5)
for i in range(ep+1): q=rng.uniform(k.lower+0.05,k.upper-0.05)
segs=scenarios.random_segs(10_000+5000+ep,4.0,1.0)
sol=S.make_solver(k,0.01); sol.reset(q); cmd=np.zeros(6); hist=[]
for dur,vw,ww in segs:
    tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
    for _ in range(int(round(dur/0.01))):
        new=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        const=np.allclose(new,cmd) and np.linalg.norm(new)>0; cmd=new
        sol.info={}; qn=sol.step(q.copy(),cmd.copy()); hist.append(((qn-q)/0.01,const,q.copy(),dict(sol.info))); q=qn
for j in range(6):
    last=None
    for i,(qd,const,qq,inf) in enumerate(hist):
        if not const: last=None; continue
        if abs(qd[j])>0.05:
            s=np.sign(qd[j])
            if last is not None and s!=last[0] and i-last[1]<=30:
                print(f"t={i*0.01:.2f} joint{j+1} {last[2]:+.2f}->{qd[j]:+.2f} q={np.round(qq,3)} esc={inf.get('esc')} sat={inf.get('sat')} uni={inf.get('uni_w',0):.2f} rho={inf.get('rho',1):.2f}")
            last=(s,i,qd[j])
