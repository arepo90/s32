"""Trace sweep episode: python3 trace_sw.py ep [every] [params] [t0 t1]"""
import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, run, scenarios
from kin import ArmKin, rot_log
import solver as S
k=ArmKin(); ep=int(sys.argv[1]); every=int(sys.argv[2]) if len(sys.argv)>2 else 10
params=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
t0=float(sys.argv[4]) if len(sys.argv)>4 else 0; t1=float(sys.argv[5]) if len(sys.argv)>5 else 1e9
rng=np.random.default_rng(5)
for i in range(ep+1): q=rng.uniform(k.lower+0.05,k.upper-0.05)
segs=scenarios.random_segs(10_000+5000+ep,4.0,1.0)
WT=np.diag([1,1,1,.25,.25,.25]); sol=S.make_solver(k,0.01,**params); sol.reset(q); cmd=np.zeros(6); n=0
np.set_printoptions(precision=3, suppress=True, linewidth=220)
for si,(dur,vw,ww) in enumerate(segs):
    tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
    if t0<=n*0.01<=t1: print('SEG',si,'cmd(base)',np.round(tgt,3))
    for _ in range(int(round(dur/0.01))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        sol.info={}
        qn=sol.step(q.copy(),cmd.copy())
        Ta,Tb=k.fk(q),k.fk(qn)
        xa=np.concatenate([(Tb[:3,3]-Ta[:3,3])/0.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/0.01])
        wa,wc=WT@xa,WT@cmd; nc=np.linalg.norm(wc); al=of=0
        if nc>1e-9: ch=wc/nc; al=wa@ch/nc; of=np.linalg.norm(wa-wa@ch*ch)/nc
        if n%every==0 and t0<=n*0.01<=t1:
            U,S_,Vt=np.linalg.svd(WT@k.jacobian(q))
            dem=np.abs(U.T@wc)/max(nc,1e-9)
            pr=sol.info.get('probes'); ps=''
            if pr: ps=' '.join(f"[{c[0]['w']:.2f},{c[0]['prog']:.4f},{c[0]['head']:.2f},{c[0]['dF']:.4f}|{c[1]['w']:.2f},{c[1]['prog']:.4f},{c[1]['head']:.2f},{c[1]['dF']:.4f}]" for c in pr)
            print(f"{n*0.01:5.2f} al={al:6.3f} of={of:6.3f} q={q} qd={(qn-q)/0.01} S={S_[-2:]} dem={dem[-2:]} rho={sol.info.get('rho',1):.2f} sat={sol.info.get('sat',0)} uni={sol.info.get('uni_w',0):.2f} esc={sol.info.get('esc')} {ps}")
        q=qn; n+=1
