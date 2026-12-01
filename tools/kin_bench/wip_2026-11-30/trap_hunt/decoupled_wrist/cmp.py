"""q trajectory of a case under several solver files (every 10 ticks)."""
import json,sys,numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); import run as br; from kin import ArmKin
np.set_printoptions(precision=3,suppress=True,linewidth=200)
k=ArmKin(); db=json.load(open(S+'/trap/cases.json'))
cid=int(sys.argv[1]); paths=sys.argv[2:]
c=db['cases'][cid]; q0=np.array(db['configs'][c['cfg']]['q0'])
Rw=k.R_world_base; tgt=np.concatenate([Rw.T@np.array(c['v_world']),Rw.T@np.array(c['w_world'])])
for p in paths:
    m=br.load_solver(p); s=m.make_solver(k,0.01); s.reset(q0); q=q0.copy(); cmd=np.zeros(6)
    print('==',p.split('/')[-2] if 'cands' in p else p.split('/')[-1])
    for t in range(100):
        cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
        q=np.asarray(s.step(q.copy(),cmd.copy()),float)
        if t%10==9: print(t+1,q)
