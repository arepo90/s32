"""Quick eval: python3 cands/null_escape/evalq.py [solver.py] [params-json] [nsweep]
Prints compact scenario table + small sweep aggregate (same metrics as bench)."""
import sys, json, os; sys.path.insert(0,'bench')
import numpy as np, run, scenarios
from kin import ArmKin
from concurrent.futures import ProcessPoolExecutor
SOL=sys.argv[1] if len(sys.argv)>1 else 'cands/null_escape/solver.py'
PAR=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
NS=int(sys.argv[3]) if len(sys.argv)>3 else 60
def one(args):
    kind,key=args
    kin=ArmKin(); mod=run.load_solver(SOL)
    if kind=='sc':
        sc=scenarios.build(kin)[key]
    else:
        rng=np.random.default_rng(5); 
        for i in range(key+1): q0=rng.uniform(kin.lower+0.05,kin.upper-0.05)
        sc=dict(q0=q0,segs=scenarios.random_segs(10_000+5*1000+key,4.0,1.0))
    r=run.run_scenario(mod,kin,sc,PAR); r.pop('segments',None) if kind=='sw' else None
    return kind,key,r
if __name__=='__main__':
    kin=ArmKin(); names=list(scenarios.build(kin))
    jobs=[('sc',n) for n in names]+[('sw',i) for i in range(NS)]
    with ProcessPoolExecutor(8) as ex: res=list(ex.map(one,jobs))
    sw=[]
    for kind,key,r in res:
        if kind=='sc':
            segs=' '.join(f"{s['progress']:.2f}/{s['off']:.2f}" if s['progress'] is not None else '-' for s in r['segments'][:8])
            print(f"{key:22s} p={r['progress']:.3f} off={r['off']:.3f} st={r['stuck']:.3f} qdd={r['qdd_pk']:5.1f} jk={r['jerky']} lv={r['lim_viol']} vv={r['vel_viol']} dr={r['drift']:.4f} ms={r['ms_p99']:.2f} | {segs}")
        else: sw.append(r)
    P=np.array([e['progress'] for e in sw]); O=np.array([e['off'] for e in sw])
    print(f"SWEEP n={len(sw)} nan={sum(e['nan'] for e in sw)} lv={sum(e['lim_viol']>0 for e in sw)} vv={sum(e['vel_viol']>0 for e in sw)} p_mean={P.mean():.3f} p10={np.percentile(P,10):.3f} pmin={P.min():.3f} off_mean={O.mean():.3f} off90={np.percentile(O,90):.3f} offmax={O.max():.3f} stuck={np.mean([e['stuck'] for e in sw]):.3f} qdd90={np.percentile([e['qdd_pk'] for e in sw],90):.1f} jerky={sum(e['jerky'] for e in sw)} drift={max(e['drift'] for e in sw):.4f}")
