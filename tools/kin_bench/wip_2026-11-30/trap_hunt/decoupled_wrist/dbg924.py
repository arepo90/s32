import json,sys,numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); import run as br; from kin import ArmKin
np.set_printoptions(precision=4,suppress=True,linewidth=200)
k=ArmKin(); db=json.load(open(S+'/trap/cases.json'))
cid=int(sys.argv[1]); K=int(sys.argv[2]); path=sys.argv[3] if len(sys.argv)>3 else S+'/cands/decoupled_wrist/solver.py'
c=db['cases'][cid]; q=np.array(db['configs'][c['cfg']]['q0'])
Rw=k.R_world_base; tgt=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])])
m=br.load_solver(path); s=m.make_solver(k,0.01); s.reset(q); cmd=np.zeros(6)
# spy on internals
cap={}
o_dec=s._decoupled; o_bs=s._bscale; o_l6=s._solve_locked6
def dec(ctx,weak,plan,*a):
    r=o_dec(ctx,weak,plan,*a); cap.setdefault('dec',[]).append((weak,r[0].copy(),r[1]['locked'],r[2]['locked'])); return r
def bs(qd,blo,bhi):
    r=o_bs(qd,blo,bhi); cap.setdefault('bs',[]).append((qd.copy(),r.copy())); return r
def l6(*a):
    r=o_l6(*a); cap.setdefault('l6',[]).append(r.copy()); return r
s._decoupled=dec; s._bscale=bs; s._solve_locked6=l6
for t in range(K+1):
    cap.clear()
    cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
    qn=np.asarray(s.step(q.copy(),cmd.copy()),float)
    if t>=K-1:
        print('t',t,'q',q,'fallback',s.dbg.get('fallback'))
        for kk,v in cap.items():
            for x in v: print('  ',kk,x)
        print('   dbg gate',s.dbg.get('gate'),'mu',s.dbg.get('mu'),'qn-q',(qn-q)/0.01)
    q=qn
