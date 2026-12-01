"""Step-by-step trace of dls_tuned on one trapfind case (same ramped command, 1.0 s from fresh reset).
Logs per tick: along/off (weighted, / |cmd|), smin_w, lam, clamped joints (in order), active bound, speed
scale s, accel-limit factor, q distance to nearest limit; and at a few ticks the box-LS first-order optimum."""
import json, sys, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br, trapfind as tf
from kin import ArmKin, rot_log
kin=ArmKin(); DT=0.01; WT=np.diag([1,1,1,.25,.25,.25])
path=sys.argv[2] if len(sys.argv)>2 else S+'/cands/baselines/dls_tuned.py'
mod=br.load_solver(path)
cid=int(sys.argv[1]); db=json.load(open(S+'/trap/cases.json')); c=[x for x in db['cases'] if x['id']==cid][0]
q=np.array(db['configs'][c['cfg']]['q0'],float); v,w=np.array(c['v_world']),np.array(c['w_world'])
print(f"case {cid} {c['cat']} {c['cmd']} label {c['label']}/{c['label_strict']} p1={c['progress1']} near={c['near_limit']} past={c['reach_rel']['past_limits']}")
print('q0',np.round(q,3))
s=mod.make_solver(kin,DT); s.reset(q.copy())
# instrument: wrap _dls to capture lam; replicate clamp loop bookkeeping by re-running the loop logic
Rw=kin.R_world_base; tgt=np.concatenate([Rw.T@v,Rw.T@w]); cmd=np.zeros(6)
names=['J1','J2','J3','J4','J5','J6']
for k in range(100):
    cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
    Jw=WT@kin.jacobian(q); sv=np.linalg.svd(Jw,compute_uv=False)
    lo,up=s._bounds(q)
    # replay the clamp loop to know the clamped order
    xw=WT@cmd; free=np.ones(6,bool); qd=np.zeros(6); order=[]
    for _ in range(6):
        res=xw-Jw[:,~free]@qd[~free]; qd[free]=s._dls(Jw[:,free],res)
        sc=np.max(np.abs(qd)/s.vmax); qs=qd/sc if sc>1 else qd
        viol=np.maximum(qs-up,lo-qs); viol[~free]=-1; j=int(np.argmax(viol))
        if viol[j]<=1e-12: qd=qs; break
        free[j]=False; qd[j]=np.clip(qs[j],lo[j],up[j]); order.append(f"{names[j]}{'+' if qs[j]>up[j] else '-'}@{qd[j]:+.2f}")
    qprev=s.qd_prev.copy()
    qn=np.asarray(s.step(q.copy(),cmd.copy()),float); qdo=(qn-q)/DT
    Ta,Tb=kin.fk(q),kin.fk(qn)
    xa=WT@np.concatenate([(Tb[:3,3]-Ta[:3,3])/DT,rot_log(Tb[:3,:3]@Ta[:3,:3].T)/DT])
    nc=np.linalg.norm(xw); ch=xw/nc; al=xa@ch/nc; of=np.linalg.norm(xa-xa@ch*ch)/nc
    dl=np.minimum(q-kin.lower,kin.upper-q)
    if k<5 or k%5==0 or k>95:
        fo=''
        if k%20==0:
            vb=kin.vmax*0.1; p1,o1,dq1=tf.first_order(Jw,xw,np.maximum(-vb,kin.lower-q),np.minimum(vb,kin.upper-q)); fo=f' | boxLS p1={p1:.2f} off1={o1:.2f}'
        print(f"t={k*DT:.2f} al={al:+.2f} off={of:.2f} smin={sv[-1]:.3f} clamp=[{' '.join(order)}] |qd|={np.abs(qdo).max():.2f} lim-dist min={dl.min():.3f}({names[int(dl.argmin())]}) q={np.round(qn,3).tolist()}{fo}")
    q=qn
