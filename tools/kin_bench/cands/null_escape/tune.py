"""python3 tune.py '<json list of param dicts>' [nsweep] -> compact table per param set."""
import sys, json; sys.path.insert(0,'bench')
import numpy as np, run, scenarios
from kin import ArmKin
from concurrent.futures import ProcessPoolExecutor
SOL='cands/null_escape/solver.py'
def one(args):
    pi,par,kind,key=args
    kin=ArmKin(); mod=run.load_solver(SOL)
    if kind=='sc': sc=scenarios.build(kin)[key]
    else:
        rng=np.random.default_rng(5)
        for i in range(key+1): q0=rng.uniform(kin.lower+0.05,kin.upper-0.05)
        sc=dict(q0=q0,segs=scenarios.random_segs(10_000+5*1000+key,4.0,1.0))
    r=run.run_scenario(mod,kin,sc,par); r.pop('segments',None)
    return pi,kind,key,r
if __name__=='__main__':
    PS=json.loads(sys.argv[1]); NS=int(sys.argv[2]) if len(sys.argv)>2 else 60
    names=list(scenarios.build(ArmKin()))
    jobs=[(pi,p,'sc',n) for pi,p in enumerate(PS) for n in names]+[(pi,p,'sw',i) for pi,p in enumerate(PS) for i in range(NS)]
    with ProcessPoolExecutor(14) as ex: res=list(ex.map(one,jobs,chunksize=2))
    short={'nominal_translate':'nT','nominal_rotate':'nR','wrist_cross':'wX','wrist_lost_dir':'wL','wrist_lost_dir_exact':'wE','boot_zero':'bZ','elbow_stretch':'eS','shoulder_pass':'sP','joint_limit_roll':'jL','random_joystick':'rJ','random_joystick_fast':'rF'}
    for pi,p in enumerate(PS):
        sc={k:r for i,kd,k,r in res if i==pi and kd=='sc'}; sw=[r for i,kd,k,r in res if i==pi and kd=='sw']
        P=np.array([e['progress'] for e in sw]); O=np.array([e['off'] for e in sw])
        print(json.dumps(p))
        print('  '+' '.join(f"{short[k]}={r['progress']:.2f}/{r['off']:.2f}/{r['stuck']:.2f}" for k,r in sc.items()))
        bad=[k for k,r in sc.items() if r['lim_viol'] or r['vel_viol'] or r['nan'] or r['jerky']]
        print(f"  SW p={P.mean():.3f} p10={np.percentile(P,10):.3f} off={O.mean():.3f} off90={np.percentile(O,90):.3f} stuck={np.mean([e['stuck'] for e in sw]):.3f} jerky={sum(e['jerky'] for e in sw)} viol={sum(e['lim_viol']+e['vel_viol'] for e in sw)} nan={sum(e['nan'] for e in sw)} qdd90={np.percentile([e['qdd_pk'] for e in sw],90):.1f} | scen_flags={bad} sc_qddmax={max(r['qdd_pk'] for r in sc.values()):.1f}")
