import sys, numpy as np, json
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br
from kin import ArmKin; from trapfind import command_world
kin=ArmKin(); np.set_printoptions(precision=4,suppress=True,linewidth=200)
mod=br.load_solver(sys.argv[2] if len(sys.argv)>2 else 'trace_ne.py')
Rr={r['id']:r for r in json.load(open(S+'/trap/res_interim.json'))['results']}
i=int(sys.argv[1]); r=Rr[i]; q=np.array(r['q_final']); n=('-' if r['cmd'][0]=='+' else '+')+r['cmd'][1:]
v,w=command_world(kin,q,n); tgt=np.concatenate([kin.R_world_base.T@v,kin.R_world_base.T@w])
s=mod.make_solver(kin,0.01); s.reset(q); cmd=np.zeros(6)
for k in range(100):
    cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
    s.info={}
    qn=s.step(q.copy(),cmd.copy())
    if k in (0,1,10,40,99):
        print('k',k,'q',q)
        for pr in s.info.get('probes',[]):
            for c in pr: print('   d',c['d'],'w %.3f prog %.5f head %.3f dF %.4f prev %.2f'%(c['w'],c['prog'],c['head'],c['dF'],c['prev']))
        print('   qd', (qn-q)/0.01)
    q=qn
