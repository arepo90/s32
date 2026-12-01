"""From each case's end state (q_final of the 1 s run), press the OPPOSITE key for 1 s
(fresh reset, ramp from 0, like the node). Tool commands are recomputed at q_final."""
import json, sys, numpy as np, time
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S+'/bench'); sys.path.insert(0, S+'/trap')
import run as br
from kin import ArmKin
from trapfind import pmap, command_world
kin=ArmKin()
R=json.load(open(sys.argv[1])); solver=sys.argv[2]; out=sys.argv[3]
mod=br.load_solver(solver)
def opp(n): return ('-' if n[0]=='+' else '+')+n[1:]
def task(r):
    q=r['q_final']; v,w=command_world(kin,q,opp(r['cmd']))
    sc=dict(q0=q,segs=[(1.0,v,w)])
    o=br.run_scenario(mod,kin,sc,{})
    return dict(id=r['id'], fwd=r['progress'], back=o['progress'], back_off=o['off'])
t=time.time(); res=pmap(task, R['results'], 2); print(len(res),'in',time.time()-t)
json.dump(res, open(out,'w'))
