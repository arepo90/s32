"""Probe the steering plan / om split at a case's q0 (full command)."""
import json,sys,math,numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); import run as br; from kin import ArmKin
np.set_printoptions(precision=3,suppress=True,linewidth=200)
k=ArmKin(); db=json.load(open(S+'/trap/cases.json'))
cid=int(sys.argv[1]); path=sys.argv[2] if len(sys.argv)>2 else S+'/cands/decoupled_wrist/solver.py'
c=db['cases'][cid]; q=np.array(db['configs'][c['cfg']]['q0'])
Rw=k.R_world_base; tw=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])])
m=br.load_solver(path); s=m.make_solver(k,0.01)
T,z,p=s._frames(q); pe=T[:3,3]; wc=p[4]; r=pe-wc
Ja=np.column_stack([np.cross(z[i],wc-p[i]) for i in range(3)])
print('Ja sv',np.linalg.svd(Ja,compute_uv=False),'q',q)
v,w=tw[:3],tw[3:]
vwc=v-np.cross(w,r)
qa=np.linalg.solve(Ja,vwc); print('exact qa',qa)
om=w-z[:3].T@qa
a4,a5,a6=z[3],z[4],z[5]; n=np.cross(a4,a5); n/=np.linalg.norm(n)
print('w',w,'w_arm',z[:3].T@qa,'om',om,' om.a4 %.3f om.a5 %.3f om.n %.3f'%(om@a4,om@a5,om@n))
blo,bhi,lo,hi=s._bounds(q); s._svd_cache={}
print('plan', s._steer_plan(q,a4,a5,a6,om,blo,bhi,lo,hi)[:3])
# what if arm is solved with sig_w weak-scaling
qa2,ia=s._solve_sub(Ja,vwc,s.vmax[:3],blo[:3],bhi[:3],s.sig_w_arm,s.sig_floor_arm)
om2=w-z[:3].T@qa2; print('weak qa',qa2,'om2.a5 %.3f om2.n %.3f'%(om2@a5,om2@n), 'plan2', s._steer_plan(q,a4,a5,a6,om2,blo,bhi,lo,hi)[:3])
# replicate candidate table
sn=float(a6@n); cc=float(a6@a4); w4,wn=float(om@a5),float(om@n); phi=math.atan2(wn,w4); dp=phi%math.pi
print('sn %.4f c %.3f phi %.3f dp %.3f  s_tie %.4f'%(sn,cc,phi,dp,s.s_tie))
for d,delta in ((1,dp),(-1,dp-math.pi)):
    t=1.0; q4t=q[3]+delta; d6=-delta/(cc if abs(cc)>0.3 else math.copysign(0.3,cc)); q6t=q[5]+d6
    lim=[]
    if q4t>hi[3]: t=min(t,max(hi[3]-q[3],0)/delta); lim.append('J4hi')
    if q4t<lo[3]: t=min(t,max(q[3]-lo[3],0)/-delta); lim.append('J4lo')
    if q6t>hi[5]: t=min(t,max(hi[5]-q[5],0)/d6); lim.append('J6hi')
    if q6t<lo[5]: t=min(t,max(q[5]-lo[5],0)/-d6); lim.append('J6lo')
    print(f'  d={d:+d} delta={delta:+.3f} t={t:.3f} err={abs(delta)*(1-t):.3f} lim={lim} q4t={q4t:+.3f} q6t={q6t:+.3f}')
if abs(sn)>=s.s_tie:
    dh=1 if (-cc*wn*sn)>0 else -1; print('  exact-inverse J4 dir',dh)
