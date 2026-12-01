"""Hold the key 3 s on every case the oracle labels BLOCKED_* (spec label) and measure, over the
last 2 s: joint path length vs net displacement (buzz), qd sign reversals with |qd|>0.01 rad/s,
EE along/off (weighted m), and peak |qdd|."""
import json, sys, numpy as np, time
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
from trapfind import pmap
kin=ArmKin(); W=np.array([1,1,1,.25,.25,.25])
db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']
ids=[c for c in db['cases'] if c['label'].startswith('BLOCKED')]
mod=br.load_solver(sys.argv[1]); out=sys.argv[2]
def task(c):
    q=np.array(cfgs[c['cfg']]['q0']); s=mod.make_solver(kin,0.01); s.reset(q.copy())
    tgt=np.concatenate([kin.R_world_base.T@np.array(c['v_world']),kin.R_world_base.T@np.array(c['w_world'])]); cmd=np.zeros(6)
    qs=[q.copy()]
    for k in range(300):
        cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
        q=np.asarray(s.step(q.copy(),cmd.copy()),float); qs.append(q.copy())
    qs=np.array(qs)[100:]; qd=np.diff(qs,axis=0)/0.01
    path=np.abs(np.diff(qs,axis=0)).sum(0); net=np.abs(qs[-1]-qs[0])
    rev=0
    for j in range(6):
        sg=np.sign(qd[:,j])*(np.abs(qd[:,j])>0.01); nz=sg[sg!=0]; rev+=int(np.sum(nz[1:]!=nz[:-1]))
    Ta,Tb=kin.fk(qs[0]),kin.fk(qs[-1]); d=W*np.concatenate([Tb[:3,3]-Ta[:3,3],br.rot_log(Tb[:3,:3]@Ta[:3,:3].T)])
    ch=W*tgt/np.linalg.norm(W*tgt); al=d@ch; off=np.linalg.norm(d-al*ch)
    return dict(id=c['id'], label=c['label'], buzz=float((path-net).max()), path=float(path.max()), rev=rev, al=float(al), off=float(off), qdd=float(np.abs(np.diff(qd,axis=0)).max()/0.01))
t=time.time(); res=pmap(task, ids, 2); print(len(ids),'cases',time.time()-t)
json.dump(res, open(out,'w'))
