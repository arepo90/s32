import json, sys, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
kin=ArmKin(); W=np.array([1,1,1,.25,.25,.25])
mod=br.load_solver(sys.argv[2] if len(sys.argv)>2 else 'trace_ne.py')
db=json.load(open(S+'/trap/cases.json')); C={c['id']:c for c in db['cases']}; cfgs=db['configs']
bo=sys.argv[1].startswith('bo')
cid=int(sys.argv[1].lstrip('bo')); c=dict(C[cid]); q=np.array(cfgs[c['cfg']]['q0'])
if bo:
    from trapfind import command_world
    Rr={r['id']:r for r in json.load(open(S+'/trap/res_interim.json'))['results']}
    q=np.array(Rr[cid]['q_final']); n=c['cmd']; n=('-' if n[0]=='+' else '+')+n[1:]
    v,w=command_world(kin,q,n); c['v_world'],c['w_world'],c['cmd']=list(v),list(w),'BACKOUT '+n
print('case',cid,c['cat'],c['cmd'],c['label'],c['label_strict'],'p1',c['progress1'],'off1',c['off1'],'near',c['near_limit'],'lim1st',c['lim_active_1st'],'pf',c['reach_lim']['path_frac'])
print('q0',np.round(q,4)); print('reach_rel past', c['reach_rel']['past_limits'], 'q*', c['reach_rel']['q_star'])
s=mod.make_solver(kin,0.01); s.reset(q)
Rw=kin.R_world_base; tgt=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])]); cmd=np.zeros(6)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in range(100):
    cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
    qn=s.step(q.copy(),cmd.copy()); T=getattr(s,'trace',{})
    J=W[:,None]*kin.jacobian(q); dx=J@(qn-q)/0.01; ch=W*cmd/np.linalg.norm(W*cmd); al=dx@ch; off=np.linalg.norm(dx-al*ch)
    if k in (0,1,2,3,5,8,12,20,30,50,99) or (len(sys.argv)>3):
        print(f'k={k:2d} prog={al/np.linalg.norm(W*cmd):.3f} off={off/np.linalg.norm(W*cmd):.3f} esc={T.get("esc")} rho_full={T.get("rho_full")} rho_sns={T.get("rho_sns")} su={T.get("su",0):.3f} uni_w={T.get("uni_w")} sat={np.where(T.get("sat",np.zeros(6,bool)))[0]+1}')
        print('   qd_full', T.get('qd_full'), ' qd_sns', T.get('qd_sns'), ' out', T.get('qd_out'))
        if 'score_sns' in T: print('   score_sns %.4f score_uni %.4f'%(T['score_sns'],T['score_uni']))
        print('   S', T.get('S'), ' q', np.round(q,3), ' lo/hi', T.get('lo'), T.get('hi'))
    q=qn
