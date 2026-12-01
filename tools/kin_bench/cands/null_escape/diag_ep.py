import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, run, scenarios
from kin import ArmKin, rot_log
import solver as S
k=ArmKin(); N=int(sys.argv[1]); params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
WT=np.diag([1,1,1,.25,.25,.25]); rng=np.random.default_rng(5)
for ep in range(N):
    q=rng.uniform(k.lower+0.05,k.upper-0.05); segs=scenarios.random_segs(10_000+5000+ep,4.0,1.0)
    sol=S.make_solver(k,0.01,**params); sol.reset(q); cmd=np.zeros(6); cnt={}
    for dur,vw,ww in segs:
        tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
        for _ in range(int(round(dur/0.01))):
            cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
            sol.info={}; qn=sol.step(q.copy(),cmd.copy())
            Ta,Tb=k.fk(q),k.fk(qn)
            xa=np.concatenate([(Tb[:3,3]-Ta[:3,3])/0.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/0.01])
            wa,wc=WT@xa,WT@cmd; nc=np.linalg.norm(wc)
            if nc>0.01 and sol.info.get('esc') and sol.info.get('esc_sig',1)<0.02:
                ch=wc/nc; al=wa@ch; of=np.linalg.norm(wa-al*ch)
                c=cnt.setdefault('agree' if sol.info.get('esc_agree') else 'opp',[0,0,0]); c[0]+=1; c[1]+=al/nc; c[2]+=of/nc
            q=qn
    if cnt: print(ep, {k_:(v[0], round(v[1]/v[0],2), round(v[2]/v[0],2)) for k_,v in cnt.items()})
