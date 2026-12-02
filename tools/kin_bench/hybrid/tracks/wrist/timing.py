import sys, time, numpy as np
sys.path.insert(0,'..'); sys.path.insert(0,'../../bench')
import gates
kin=gates.ArmKin()
for p in sys.argv[1:]:
    mod=gates.load(p); s=mod.make_solver(kin,0.01); q=np.array([0,-1.7,0.969,0,0.03,0.]); s.reset(q)
    Rw=kin.R_world_base; ts=[]
    rng=np.random.default_rng(0)
    for k in range(1500):
        if k%100==0: tw=np.concatenate([Rw.T@rng.normal(size=3)*0.1, Rw.T@rng.normal(size=3)*0.3])
        t0=time.perf_counter(); q=s.step(q,tw); ts.append(time.perf_counter()-t0)
    ts=np.array(ts)*1e3; print(p, 'median %.3f p99 %.3f max %.2f ms'%(np.median(ts),np.percentile(ts,99),ts.max()))
