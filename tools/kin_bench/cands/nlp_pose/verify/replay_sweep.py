import sys, numpy as np
sys.path.insert(0,'bench')
import run, scenarios
from kin import ArmKin
kin=ArmKin(); idx=int(sys.argv[2]); seed=77
rng=np.random.default_rng(seed)
for i in range(idx+1): q0=rng.uniform(kin.lower+0.05,kin.upper-0.05)
segs=scenarios.random_segs(10_000+seed*1000+idx,4.0,1.0)
print('q0',np.round(q0,3))
for s in segs: print('  seg',s[0].__round__(2),np.round(s[1],3),np.round(s[2],3))
for sv in sys.argv[1].split(','):
    mod=run.load_solver(sv)
    r=run.run_scenario(mod,kin,dict(q0=q0,segs=segs),{})
    print(sv.split('/')[-1], 'prog %.3f off %.3f stuck %.3f'%(r['progress'],r['off'],r['stuck']), [(s['progress'] and round(s['progress'],2), s['off'] and round(s['off'],2)) for s in r['segments']], r['q_final'])
