"""Per-tick trace for a solver on a scenario (holdout or visible or custom).
usage: python3 cands/baselines/verify/trace.py <solver.py> <scenario_name> [holdout] [every]"""
import sys, os, importlib.util
import numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin, rot_log
import run, scenarios
L=0.25; WT=np.diag([1,1,1,L,L,L])
def trace(mod, kin, sc, every=10, params={}):
    solver = mod.make_solver(kin, run.DT, **params); q=np.asarray(sc['q0'],float).copy(); solver.reset(q.copy())
    Rw=kin.R_world_base; cmd=np.zeros(6); t=0; rows=[]
    for si,(dur,vw,ww) in enumerate(sc['segs']):
        tgt=np.concatenate([Rw.T@vw,Rw.T@ww])
        for k in range(int(round(dur/run.DT))):
            cmd=np.concatenate([run.ramp(cmd[:3],tgt[:3],run.A_LIN),run.ramp(cmd[3:],tgt[3:],run.A_ANG)])
            qn=np.asarray(solver.step(q.copy(),cmd.copy()),float)
            Ta,Tb=kin.fk(q),kin.fk(qn)
            xa=np.concatenate([(Tb[:3,3]-Ta[:3,3])/run.DT, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/run.DT])
            wa,wc=WT@xa,WT@cmd; nc=np.linalg.norm(wc)
            al=of=np.nan
            if nc>1e-9: al=wa@wc/nc/nc; of=np.linalg.norm(wa-(wa@wc/nc)*wc/nc)/nc
            smin=np.linalg.svd(WT@kin.jacobian(qn),compute_uv=False)[-1]
            if t%every==0: rows.append((t,si,al,of,np.linalg.norm(wa),smin,qn.copy(),(qn-q)/run.DT))
            q=qn; t+=1
    return rows
if __name__=='__main__':
    kin=ArmKin(); mod=run.load_solver(sys.argv[1])
    if len(sys.argv)>3 and sys.argv[3]=='holdout':
        spec=importlib.util.spec_from_file_location('h','holdout/holdout_scenarios.py'); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h); scs=h.build(kin)
    else: scs=scenarios.build(kin)
    ev=int(sys.argv[4]) if len(sys.argv)>4 else 10
    np.set_printoptions(precision=3,suppress=True,linewidth=200)
    for t,si,al,of,na,sm,q,qd in trace(mod,kin,scs[sys.argv[2]],ev):
        print(f'{t:5d} s{si} along={al:6.3f} off={of:6.3f} |wa|={na:6.3f} smin={sm:.4f} q={q} qd={qd}')
