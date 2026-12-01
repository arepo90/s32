import json, sys, os, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
kin=ArmKin(); W=np.array([1,1,1,.25,.25,.25]); np.set_printoptions(precision=3,suppress=True,linewidth=200)
db=json.load(open(S+'/trap/cases.json')); C={c['id']:c for c in db['cases']}; cfgs=db['configs']
c=C[int(sys.argv[1])]; q=np.array(cfgs[c['cfg']]['q0'])
for sp in sys.argv[2:]:
    mod=br.load_solver(sp); s=mod.make_solver(kin,0.01,**json.loads(os.environ.get("PRM","{}"))); s.reset(q.copy()); qq=q.copy()
    tgt=np.concatenate([kin.R_world_base.T@np.array(c['v_world']),kin.R_world_base.T@np.array(c['w_world'])]); cmd=np.zeros(6)
    out=[]
    for k in range(100):
        cmd=np.concatenate([br.ramp(cmd[:3],tgt[:3],br.A_LIN),br.ramp(cmd[3:],tgt[3:],br.A_ANG)])
        qn=np.asarray(s.step(qq.copy(),cmd.copy()))
        Ta,Tb=kin.fk(qq),kin.fk(qn); xa=W*np.concatenate([(Tb[:3,3]-Ta[:3,3]),br.rot_log(Tb[:3,:3]@Ta[:3,:3].T)])/0.01
        wc=W*cmd; nc=np.linalg.norm(wc); al=xa@wc/nc**2; of=np.linalg.norm(xa-(xa@wc/nc)*wc/nc)/nc
        out.append((al,of)); qq=qn
    print(sp.split('/')[-1], ' '.join('%d:%.2f/%.2f'%(k,*out[k]) for k in (0,5,10,20,30,50,70,99)), 'qf',qq)
