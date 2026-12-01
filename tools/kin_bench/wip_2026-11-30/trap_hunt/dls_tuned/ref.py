"""Reference comparisons for dls_tuned SLOW/stuck cases.
 p_qp  : greedy per-tick box-constrained LS servo (exact active set, true position limits + vmax box,
         tiny Tikhonov mu) driven by the identical ramped command -> what a 'perfect first-order' servo gets.
 pf1s  : fraction of the full 1.0 s commanded path that IK path-continuation (20 substeps) can track
         within the URDF limits (pf1s_rel: limits widened by 1 rad)."""
import json, sys, time, numpy as np
from scipy.optimize import lsq_linear
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br
from kin import ArmKin, rot_exp, rot_log
import trapfind as tf
kin=ArmKin(); DT=0.01; WT=np.diag([1,1,1,.25,.25,.25])

class QPRef:
    def __init__(s, mu=1e-3): s.mu=mu
    def reset(s,q): pass
    def step(s,q,x):
        Jw=WT@kin.jacobian(q); xw=WT@x*DT
        A=np.vstack([Jw, np.sqrt(s.mu)*np.eye(6)*0.01]); b=np.concatenate([xw,np.zeros(6)])
        lb=np.maximum(-kin.vmax*DT, kin.lower-q); ub=np.minimum(kin.vmax*DT, kin.upper-q)
        ub=np.maximum(ub,lb+1e-12)
        return q+lsq_linear(A,b,bounds=(lb,ub),method='bvls').x
class M:  # module shim
    @staticmethod
    def make_solver(kin,dt,**p): return QPRef()

def pathfrac(q0,c,T,lo,hi,n=20):
    q=np.array(q0,float); T0=kin.fk(q)
    for k in range(1,n+1):
        s=T*k/n; Tt=T0.copy(); Tt[:3,3]=T0[:3,3]+c[:3]*s; Tt[:3,:3]=rot_exp(c[3:]*s)@T0[:3,:3]
        q,pe,oe=tf.ik_solve(kin,Tt,q,lo,hi)
        if not(pe<1e-3 and oe<1e-2): return (k-1)/n
    return 1.0

def task(r):
    q0=r['q0']; v,w=np.array(r['v_world']),np.array(r['w_world'])
    o=br.run_scenario(M,kin,dict(q0=q0,segs=[(0.3,v,w),(0.7,v,w)]),{})
    c=tf.world_to_base(kin,v,w)
    return dict(id=r['id'], p_qp=o['progress'], off_qp=o['off'], pe_qp=o['segments'][0]['progress'],
                pf1s=pathfrac(q0,c,1.0,kin.lower,kin.upper), pf1s_rel=pathfrac(q0,c,1.0,kin.lower-1,kin.upper+1))

if __name__=='__main__':
    R=json.load(open(sys.argv[1]))['results']
    db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']; cases={c['id']:c for c in db['cases']}
    sel=[r for r in R if r['slow'] or r['progress']<0.15]
    for r in sel:
        c=cases[r['id']]; r['q0']=cfgs[c['cfg']]['q0']; r['v_world']=c['v_world']; r['w_world']=c['w_world']
    t=time.time(); out=tf.pmap(task, sel, int(sys.argv[3]) if len(sys.argv)>3 else 1)
    print(len(out),'in',round(time.time()-t),'s'); json.dump(out,open(sys.argv[2],'w'))
