"""Stretch end states (q3 within 0.1 of 2.9727 after a 1 s push, any solver run) -> press each of the
18 keys for 1 s (fresh reset). Compare solvers on progress/off; focus on the INWARD (reverse) key."""
import json, sys, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br, trapfind as tf
from kin import ArmKin
kin=ArmKin()
R=json.load(open(S+'/trap/res_dls_tuned.json'))['results']
states=[r for r in R if abs(r['q_final'][2]-2.9727)<0.1 and r['p_late'] is not None and r['p_late']<0.3]
print('stretch end states (p_late<0.3):',len(states))
opp=lambda n:('-' if n[0]=='+' else '+')+n[1:]
sol=[(n,br.load_solver(p),json.loads(pa)) for n,p,pa in [(a.split('=')[0],a.split('=')[1].split('@')[0],a.split('@')[1] if '@' in a else '{}') for a in sys.argv[1:]]]
agg={n:dict(rev=[],revoff=[],all=[],alloff=[]) for n,_,_ in sol}
for r in states:
    q=r['q_final']
    for c in tf.CMD_NAMES:
        v,w=tf.command_world(kin,q,c)
        for n,m,pa in sol:
            o=br.run_scenario(m,kin,dict(q0=q,segs=[(1.0,v,w)]),pa)
            agg[n]['all'].append(o['progress']); agg[n]['alloff'].append(o['off'])
            if c==opp(r['cmd']): agg[n]['rev'].append(o['progress']); agg[n]['revoff'].append(o['off'])
for n,a in agg.items():
    print(f"{n:8s} reverse key: prog mean {np.mean(a['rev']):.3f} min {np.min(a['rev']):.3f} off mean {np.mean(a['revoff']):.3f} | all 18 keys: prog mean {np.mean(a['all']):.3f}, n<0.15 {sum(np.array(a['all'])<0.15)}, off mean {np.mean(a['alloff']):.3f}")
    print('   rev per state:',' '.join(f'{x:.2f}' for x in a['rev']))
