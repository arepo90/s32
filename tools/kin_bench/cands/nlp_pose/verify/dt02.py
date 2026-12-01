import sys, json, numpy as np
sys.path.insert(0,'bench')
import run, scenarios
from kin import ArmKin
kin=ArmKin(); mod=run.load_solver(sys.argv[1])
run.DT=0.02
scs=scenarios.build(kin)
print('dt=0.02')
for n,sc in scs.items():
    r=run.run_scenario(mod,kin,sc,{})
    print(f"{n:22s} prog {r['progress']:.3f} off {r['off']:.3f} stuck {r['stuck']:.3f} drift {r['drift']:.4f} qd_pk {r['qd_pk']:.3f} vv {r['vel_viol']} qdd {r['qdd_pk']:.1f} jerky {r['jerky']} lim {r['lim_viol']} nan {r['nan']}", ' segs', ' '.join(f"{s['progress']:.2f}/{s['off']:.2f}" if s['progress'] is not None else '-' for s in r['segments'][:8]))
