import sys, json; sys.path.insert(0,'bench'); sys.path.insert(0,'cands/null_escape')
import numpy as np, run, scenarios
from kin import ArmKin
import solver as S
k=ArmKin(); name=sys.argv[1]; params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
sc=scenarios.build(k)[name]; q=np.array(sc['q0'],float)
sol=S.make_solver(k,0.01,**params); sol.reset(q); cmd=np.zeros(6); qdp=np.zeros(6); n=0
np.set_printoptions(precision=3, suppress=True, linewidth=220)
for si,(dur,vw,ww) in enumerate(sc['segs']):
    tgt=np.concatenate([k.R_world_base.T@vw,k.R_world_base.T@ww])
    for _ in range(int(round(dur/0.01))):
        cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],1.5),run.ramp(cmd[3:],tgt[3:],5.0)])
        sol.info={}; qn=sol.step(q.copy(),cmd.copy()); qd=(qn-q)/0.01
        qdd=np.max(np.abs(qd-qdp))/0.01
        if qdd>20: print(f"{n*0.01:.2f} seg{si} qdd={qdd:.1f} |cmd|={np.linalg.norm(cmd):.4f} qd={qd} qdprev={qdp} sat={sol.info.get('sat')} esc={sol.info.get('esc')} rho={sol.info.get('rho')}")
        qdp=qd; q=qn; n+=1
