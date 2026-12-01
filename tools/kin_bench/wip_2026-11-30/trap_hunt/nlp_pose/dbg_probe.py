"""Print band / free probe values per tick for a case (patched copy)."""
import sys, json, numpy as np
sys.argv += []
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap/nlp_pose')
import run as br
from kin import ArmKin
import trace as T
import solver_fix as SF
cid=int(sys.argv[1]); kin=ArmKin(); c=T.load_case(cid)
orig=SF.box_lsq
s=SF.NLPPose(kin,0.01)
# monkeypatch probe reporting: wrap box_lsq to capture probe s values
calls=[]
def wrap(A,b,lb,ub,max_iter=60):
    x=orig(A,b,lb,ub,max_iter); calls.append((A.shape, x.copy(), lb.copy(), ub.copy())); return x
SF.box_lsq=wrap
q=np.array(c['q0']); s.reset(q.copy()); Rw=kin.R_world_base
tgt=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])]); cmd=np.zeros(6)
for k in range(40):
    cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],1.5),br.ramp(cmd[3:],tgt[3:],5.0)])
    calls.clear(); qn=s.step(q.copy(),cmd.copy())
    if k%5==0:
        print(k,'band_off',s._band_off,'fpos',round(s.last['fpos'],3),'ncalls',len(calls))
        for sh,x,lb,ub in calls[:2]:
            print('   probe dq',np.round(x[:6],4),'s',np.round(x[6:],3),'lb3',round(lb[2],4),'ub3',round(ub[2],4))
    q=qn
print(np.round(q,4))
