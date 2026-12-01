"""'Can the user get out?': from each end state where dls_tuned was still stuck in the last 0.7 s
(p_late<0.15), press each of the 18 keys for 1 s from a fresh reset (like the node), and label that
(q_end, key) with the full trapfind oracle. Reports traps at the stuck end states and how many keys work."""
import json, sys, time, numpy as np, collections
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
import run as br, trapfind as tf
from kin import ArmKin
kin=ArmKin()
def task(a):
    sid,q,cmd,sp=a
    v,w=tf.command_world(kin,q,cmd); o=tf.oracle(kin,q,v,w)
    mod=br.load_solver(sp); r=br.run_scenario(mod,kin,dict(q0=q,segs=[(0.3,v,w),(0.7,v,w)]),{})
    pe=r['segments'][0]['progress'] or 0
    pf=o['reach_lim'].get('path_frac') or 0
    trap=r['progress']<0.15 and o['label'] in ('FEASIBLE_1ST','RECONFIG_NEAR')
    strict=r['progress']<0.15 and pe<0.15 and o['label_strict'] in ('FEASIBLE_1ST','RECONFIG_NEAR')
    return dict(src=sid,cmd=cmd,q=q,label=o['label'],label_strict=o['label_strict'],p1=o['progress1'],pf=pf,
                prog=r['progress'],pe=pe,off=r['off'],trap=trap,trap_strict=strict,trap_path=trap and pe<0.15 and pf>=0.5)
if __name__=='__main__':
    res,sp,out=sys.argv[1:4]
    R=json.load(open(res))['results']
    src=[r for r in R if r['p_late'] is not None and r['p_late']<0.15]
    jobs=[(r['id'],r['q_final'],c,sp) for r in src for c in tf.CMD_NAMES]
    t=time.time(); o=tf.pmap(task,jobs,1); print(len(o),'in',round(time.time()-t))
    json.dump(o,open(out,'w'),default=tf._jdefault)
    print('spec TRAP',sum(x['trap'] for x in o),'trap_path',sum(x['trap_path'] for x in o),'trap_strict',sum(x['trap_strict'] for x in o))
    by=collections.defaultdict(list)
    for x in o: by[x['src']].append(x)
    works=[sum(x['prog']>=0.5 for x in v) for v in by.values()]
    print('keys with progress>=0.5 per stuck end state: min',min(works),'median',np.median(works),'max',max(works))
    print('oracle strict label of the 18 keys, pooled',collections.Counter(x['label_strict'] for x in o))
    fe=[x for x in o if x['label_strict']=='FEASIBLE_1ST']; print('strict-FEASIBLE keys: n',len(fe),'mean prog %.3f'%np.mean([x['prog'] for x in fe]),'n prog<0.5',sum(x['prog']<0.5 for x in fe))
    opp=lambda n:('-' if n[0]=='+' else '+')+n[1:]
    srcc={r['id']:r['cmd'] for r in src}
    bk=[x for x in o if x['cmd']==opp(srcc[x['src']])]
    print('reverse key: mean prog %.3f, min %.3f'%(np.mean([x['prog'] for x in bk]),min(x['prog'] for x in bk)))
    for x in sorted(o,key=lambda x:(not x['trap_strict'],not x['trap_path'],not x['trap'],x['prog']))[:12]:
        print(f"  src={x['src']} {x['cmd']:8s} {x['label']}/{x['label_strict']} p1={x['p1']} pf={x['pf']} prog={x['prog']:.3f} pe={x['pe']:.3f} trap={x['trap']} strict={x['trap_strict']} path={x['trap_path']}")
