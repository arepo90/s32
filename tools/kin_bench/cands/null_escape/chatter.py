"""Chatter check: velocity reversals (|qd| > 0.05 rad/s on both sides within 0.3 s) per joint,
counted only while the command is constant (so they are solver-made). Usage: chatter.py solver N"""
import sys; sys.path.insert(0,'bench')
import numpy as np, run, scenarios
from kin import ArmKin
k=ArmKin(); mod=run.load_solver(sys.argv[1]); N=int(sys.argv[2])
rng=np.random.default_rng(5); tot=0; eps=[]
for ep in range(N):
    q=rng.uniform(k.lower+0.05,k.upper-0.05); segs=scenarios.random_segs(10_000+5000+ep,4.0,1.0)
    sol=mod.make_solver(k,0.01); sol.reset(q); cmd=np.zeros(6); hist=[]; n=0
    for dur,vw,ww in segs:
        tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
        for _ in range(int(round(dur/0.01))):
            new=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
            const=np.allclose(new,cmd) and np.linalg.norm(new)>0; cmd=new
            qn=sol.step(q.copy(),cmd.copy()); hist.append(((qn-q)/0.01,const)); q=qn
    c=0
    for j in range(6):
        last=None
        for i,(qd,const) in enumerate(hist):
            if not const: last=None; continue
            if abs(qd[j])>0.05:
                s=np.sign(qd[j])
                if last is not None and s!=last[0] and i-last[1]<=30: c+=1
                last=(s,i)
    eps.append(c); tot+=c
    if c>8: print("ep",ep,c)
print('reversals total',tot,'episodes with any',sum(e>0 for e in eps),'max',max(eps))
