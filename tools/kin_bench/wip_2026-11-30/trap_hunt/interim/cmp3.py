"""3 s hold of the same key (0.3+0.7+2.0 s segments): does the solver eventually get going?"""
import json, sys, numpy as np, time
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
from trapfind import pmap
kin=ArmKin()
db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']; cases={c['id']:c for c in db['cases']}
R=json.load(open(S+'/trap/res_interim.json'))['results']
ids=[r['id'] for r in R if r['progress']<0.5]
mod=br.load_solver(sys.argv[1]); out=sys.argv[2]
def task(i):
    c=cases[i]; v,w=np.array(c['v_world']),np.array(c['w_world'])
    r=br.run_scenario(mod,kin,dict(q0=cfgs[c['cfg']]['q0'],segs=[(0.3,v,w),(0.7,v,w),(2.0,v,w)]),{})
    sg=r['segments']
    return dict(id=i, progress=r['progress'], off=r['off'], p1s=None, seg=[(s['progress'],s['off']) for s in sg], q_final=r['q_final'], jerky=r['jerky'], lim_viol=r['lim_viol'], nan=r['nan'])
t=time.time(); res=pmap(task, ids, 2); print(len(ids),'cases',time.time()-t,'s')
json.dump(res, open(out,'w'))
