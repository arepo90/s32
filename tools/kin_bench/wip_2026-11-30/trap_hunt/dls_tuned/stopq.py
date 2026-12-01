"""Stop quality on BLOCKED_* cases: replicate trapfind's 1.0 s run tick by tick and measure, over the
LAST 0.5 s: along progress, off-direction distance / commanded distance, joint-velocity sign reversals
(|qd|>0.02 rad/s both sides), peak qdd, final |qd|, and which joints sit within 0.01 rad of a limit."""
import json, sys, time, numpy as np, collections
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br
from kin import ArmKin, rot_log
import trapfind as tf
kin=ArmKin(); DT=0.01; WT=np.diag([1,1,1,.25,.25,.25])
SOLVER=None; PARAMS={}
def run(q0,v,w,solver_path,params):
    mod=br.load_solver(solver_path); s=mod.make_solver(kin,DT,**params)
    q=np.array(q0,float); s.reset(q.copy()); Rw=kin.R_world_base
    tgt=np.concatenate([Rw.T@v,Rw.T@w]); cmd=np.zeros(6); rec=[]
    for k in range(100):
        cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
        qn=np.asarray(s.step(q.copy(),cmd.copy()),float)
        Ta,Tb=kin.fk(q),kin.fk(qn)
        xa=WT@np.concatenate([(Tb[:3,3]-Ta[:3,3])/DT, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/DT]); wc=WT@cmd
        nc=np.linalg.norm(wc); ch=wc/nc; al=xa@ch; of=np.linalg.norm(xa-al*ch)
        rec.append((nc,al,of,(qn-q)/DT)); q=qn
    return q,rec
def task(a):
    r,sp,pa=a
    q,rec=run(r['q0'],np.array(r['v_world']),np.array(r['w_world']),sp,pa)
    late=rec[50:]; cd=sum(x[0] for x in late)*DT
    qd=np.array([x[3] for x in late]); qdd=np.abs(np.diff(qd,axis=0)).max()/DT
    rev=0
    for j in range(6):
        sg=np.sign(np.where(np.abs(qd[:,j])>0.02,qd[:,j],0)); nz=sg[sg!=0]
        rev+=int(np.sum(nz[1:]!=nz[:-1]))
    atl=[f'J{i+1}{"lo" if q[i]-kin.lower[i]<0.01 else "hi"}' for i in range(6) if min(q[i]-kin.lower[i],kin.upper[i]-q[i])<0.01]
    return dict(id=r['id'], p_late=sum(x[1] for x in late)*DT/cd, off_late=sum(x[2] for x in late)*DT/cd,
                rev=rev, qdd_late=float(qdd), qd_end=float(np.abs(qd[-1]).max()),
                xd_end=float(np.linalg.norm(WT@kin.jacobian(q)@qd[-1])), at_lim_end=atl)
if __name__=='__main__':
    res=sys.argv[1]; sp=sys.argv[2]; out=sys.argv[3]; pa=json.loads(sys.argv[4]) if len(sys.argv)>4 else {}
    R=json.load(open(res))['results']
    db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']; cases={c['id']:c for c in db['cases']}
    sel=[r for r in R if r['label_strict'].startswith('BLOCKED') or r['label'].startswith('BLOCKED')]
    for r in sel:
        c=cases[r['id']]; r['q0']=cfgs[c['cfg']]['q0']; r['v_world']=c['v_world']; r['w_world']=c['w_world']
    t=time.time(); o=tf.pmap(task,[(r,sp,pa) for r in sel],1); print(len(o),'in',round(time.time()-t))
    json.dump(o,open(out,'w'))
