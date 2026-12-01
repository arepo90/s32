"""Attribute along/off of sweep episodes to tick categories (escape / joint-sat / sing / normal)."""
import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, run, scenarios
from kin import ArmKin, rot_log
import solver as S
k=ArmKin(); N=int(sys.argv[1]) if len(sys.argv)>1 else 40
params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
WT=np.diag([1,1,1,.25,.25,.25]); rng=np.random.default_rng(5)
acc={}
for ep in range(N):
    q=rng.uniform(k.lower+0.05,k.upper-0.05); segs=scenarios.random_segs(10_000+5000+ep,4.0,1.0)
    sol=S.make_solver(k,0.01,**params); sol.reset(q); cmd=np.zeros(6)
    for dur,vw,ww in segs:
        tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
        for _ in range(int(round(dur/0.01))):
            cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
            sol.info={}
            qn=sol.step(q.copy(),cmd.copy())
            Ta,Tb=k.fk(q),k.fk(qn)
            xa=np.concatenate([(Tb[:3,3]-Ta[:3,3])/0.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/0.01])
            wa,wc=WT@xa,WT@cmd; nc=np.linalg.norm(wc)
            if nc>0.01:
                ch=wc/nc; al=wa@ch; of=np.linalg.norm(wa-al*ch)
                smin=np.linalg.svd(WT@k.jacobian(q),compute_uv=False)[-1]
                cat=('esc'+('+sat' if sol.info.get('sat') else '')) if sol.info.get('esc') else ('sat' if sol.info.get('sat') else ('sing' if smin<0.06 else 'norm'))
                a=acc.setdefault(cat,[0,0,0,0,0]); a[0]+=nc*0.01; a[1]+=al*0.01; a[2]+=of*0.01; a[3]+=1; a[4]+=int(al/nc<0.1)
            q=qn
tot=sum(a[0] for a in acc.values())
for c,a in acc.items(): print(f"{c:5s} ticks={a[3]:6d} cmd_share={a[0]/tot:.3f} progress={a[1]/a[0]:.3f} off={a[2]/a[0]:.3f}  off_contrib={a[2]/tot:.3f} prog_loss={(a[0]-a[1])/tot:.3f} stuck_ticks={a[4]}")
