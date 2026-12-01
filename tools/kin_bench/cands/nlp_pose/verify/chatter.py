import sys, os, numpy as np, importlib.util
sys.path.insert(0,'bench'); sys.path.insert(0,'cands/nlp_pose/verify')
from kin import ArmKin
spec=importlib.util.spec_from_file_location('h','holdout/holdout_scenarios.py'); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
for sv in ['cands/nlp_pose/solver.py','bench/solvers/dls_baseline.py']:
    os.environ['SOLVER']=sv
    import importlib, probes_lib as P; importlib.reload(P)
    sc=h.build(P.kin)
    for nm in ['chatter_wrist','random_holdout_boot']:
        rows=P.trace(sc[nm]['q0'],sc[nm]['segs'])
        qd=np.array([r['qd'] for r in rows]); qs=np.array([r['q'] for r in rows])
        trav=np.abs(qd).sum(0)*0.01
        rev=[int(np.sum(np.diff(np.sign(qd[np.abs(qd[:,j])>0.05,j]))!=0)) for j in range(6)]
        pinned=np.mean(np.any((qs<P.kin.lower+1e-3)|(qs>P.kin.upper-1e-3),axis=1))
        near_fold=np.mean((qs[:,1]>-0.15)&(qs[:,2]<0.15))
        print(sv.split('/')[-1], nm, 'joint travel rad', np.round(trav,2), 'reversals', rev, 'frac ticks some joint at limit %.2f'%pinned, 'frac ticks folded(q2>-.15,q3<.15) %.2f'%near_fold)
