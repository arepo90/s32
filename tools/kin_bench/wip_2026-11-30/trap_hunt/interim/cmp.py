import json, sys, os, numpy as np, time
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
from trapfind import pmap
kin=ArmKin()
db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']
R=json.load(open(sys.argv[1])); solver=sys.argv[2]; out=sys.argv[3]
sel=sys.argv[4] if len(sys.argv)>4 else 'trap,slow'
ids=[r['id'] for r in R['results'] if (r['progress']<0.15 if sel=='stuck' else any(r[k] for k in sel.split(',')))]
cases={c['id']:c for c in db['cases']}
mod=br.load_solver(solver)
def task(i):
    c=cases[i]
    sc=dict(q0=cfgs[c['cfg']]['q0'], segs=[(0.3,np.array(c['v_world']),np.array(c['w_world'])),(0.7,np.array(c['v_world']),np.array(c['w_world']))])
    r=br.run_scenario(mod,kin,sc,{})
    return dict(id=i, progress=r['progress'], off=r['off'], p_early=r['segments'][0]['progress'], q_final=r['q_final'])
t=time.time(); res=pmap(task, ids, 2); print(len(ids),'cases', time.time()-t,'s')
json.dump(res, open(out,'w'))
