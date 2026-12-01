"""Per-tick trace: python3 cands/null_escape/trace.py <scenario> [every] [params-json] [t0 t1]"""
import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, scenarios, run
from kin import ArmKin, rot_log
import solver as S
k=ArmKin(); scs=scenarios.build(k)
import os
if os.environ.get("XSC"):
    import importlib.util as iu; sp=iu.spec_from_file_location("xs",os.environ["XSC"]); xm=iu.module_from_spec(sp); sp.loader.exec_module(xm); scs.update(xm.build(k))
name=sys.argv[1]; every=int(sys.argv[2]) if len(sys.argv)>2 else 10
params=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
t0=float(sys.argv[4]) if len(sys.argv)>4 else 0; t1=float(sys.argv[5]) if len(sys.argv)>5 else 1e9
sc=scs[name]; q=np.array(sc['q0'],float)
sol=S.make_solver(k,0.01,**params); sol.reset(q)
Rw=k.R_world_base; cmd=np.zeros(6); WT=np.diag([1,1,1,.25,.25,.25]); n=0
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for si,(dur,vw,ww) in enumerate(sc['segs']):
    tgt=np.concatenate([Rw.T@vw,Rw.T@ww])
    for t in range(int(round(dur/0.01))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        sol.info={}
        qn=sol.step(q.copy(),cmd.copy())
        Ta,Tb=k.fk(q),k.fk(qn)
        xa=np.concatenate([(Tb[:3,3]-Ta[:3,3])/0.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/0.01])
        wa,wc=WT@xa,WT@cmd; nc=np.linalg.norm(wc)
        al=of=0
        if nc>1e-9: ch=wc/nc; al=wa@ch/nc; of=np.linalg.norm(wa-wa@ch*ch)/nc
        if n%every==0 and t0<=n*0.01<=t1:
            S_=np.linalg.svd(WT@k.jacobian(q),compute_uv=False)
            pr=sol.info.get('probes')
            ps=''
            if pr: ps=' '.join(f"[{c[0]['w']:.2f},{c[0]['prog']:.4f},{c[0]['head']:.2f},{c[0]['dF']:.4f}|{c[1]['w']:.2f},{c[1]['prog']:.4f},{c[1]['head']:.2f},{c[1]['dF']:.4f}]" for c in pr)
            print(f"{n*0.01:5.2f} s{si} al={al:6.3f} of={of:6.3f} q={q} qd={(qn-q)/0.01} smin={S_[-2:]} rho={sol.info.get('rho',1):.3f} sat={sol.info.get('sat',0)} uni={sol.info.get('uni_w',0):.2f} esc={int(bool(sol.info.get('esc')))} {ps}")
        q=qn; n+=1
