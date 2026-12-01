import sys, json, numpy as np
sys.path.insert(0,'bench'); sys.path.insert(0,'cands/nlp_pose/verify')
import probes_lib as P
from scenarios import V, W, READY, _segs
X,Y,Z=np.eye(3); O=np.zeros(3); kin=P.kin
res={}
rng=np.random.default_rng(11)
# corners and over-stretched branch, random big commands
starts={'all_lower':kin.lower.copy(),'all_upper':kin.upper.copy(),'overstretch':np.array([0,-2.0,3.3,0,-0.5,0]),
        'in_band':np.array([0,-2.0,2.9,0,-0.5,0])}
for nm,q0 in starts.items():
    segs=[(0.5, rng.normal(0,3*V,3), rng.normal(0,3*W,3)) for _ in range(12)]+[(1.0,O,O)]
    rows=P.trace(q0,_segs(*segs)); d=P.summarize(rows); d.pop('segs')
    res[nm]=d; print(nm, json.dumps(d))
# 10x commands at READY
rows=P.trace(READY,_segs((2.0,10*V*X,10*W*Y),(1.0,O,O))); d=P.summarize(rows); print('10x', json.dumps(d))
# timing: worst-case single step over a long random run near singularities
import time
s=P.mod.make_solver(kin,0.01); q=np.array([0,-1.7,0.969,0.8,0,0]); s.reset(q.copy()); ts=[]
for k in range(3000):
    tw=rng.normal(0,1,6)*np.r_[V,V,V,W,W,W]
    t0=time.perf_counter(); q=s.step(q.copy(),tw); ts.append(time.perf_counter()-t0)
ts=np.array(ts)*1e3; print('timing white-noise twist 3000 ticks: med %.2f p99 %.2f max %.2f ms'%(np.median(ts),np.percentile(ts,99),ts.max()), 'finite',np.all(np.isfinite(q)))
