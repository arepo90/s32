import json, os, sys
import numpy as np
SP='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP+'/bench')
from kin import ArmKin
import run as benchrun
cid=int(sys.argv[1]); ticks=[int(x) for x in sys.argv[2].split(',')]
path = sys.argv[3] if len(sys.argv)>3 else SP+'/cands/null_escape/solver.py'
db=json.load(open(SP+'/trap/cases.json')); c=next(x for x in db['cases'] if x['id']==cid)
q=np.array(db['configs'][c['cfg']]['q0']); kin=ArmKin(); mod=benchrun.load_solver(path); S=mod.make_solver(kin,0.01); S.reset(q)
Rw=kin.R_world_base; tgt=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])]); cmd=np.zeros(6)
W=np.array([1,1,1,.25,.25,.25])
for t in range(max(ticks)+1):
    cmd=np.concatenate([benchrun.ramp(cmd[:3],tgt[:3],benchrun.A_LIN),benchrun.ramp(cmd[3:],tgt[3:],benchrun.A_ANG)])
    S.info={}; qn=S.step(q.copy(),cmd.copy())
    if t in ticks:
        J=W[:,None]*kin.jacobian(q); U,s,Vt=np.linalg.svd(J); ch=W*cmd/np.linalg.norm(W*cmd)
        print(f't={t} q={np.round(q,3)} sv={np.round(s,4)} dem(u.c)={np.round(U.T@ch,3)}')
        print('   v_min', np.round(Vt[-1],3))
        for pr in S.info.get('probes',[]):
            for x in pr: print('   probe d=',np.round(x['d'],3),{k:round(float(v),4) for k,v in x.items() if k!='d'})
        print('   info',{k:v for k,v in S.info.items() if k!='probes'}, 'qd',np.round((qn-q)/.01,3))
    q=np.asarray(qn)
