import sys, numpy as np
sys.path.insert(0,'bench')
import run
from kin import ArmKin
from scenarios import V,W
kin=ArmKin(); q0=np.array([-1.305,-1.656,3.057,0.82,-0.079,1.281])
I=np.eye(3);O=np.zeros(3)
for sv in sys.argv[1].split(','):
    mod=run.load_solver(sv); out=[]
    for k in range(12):
        ax=I[k%6 if k%6<3 else k%6-3]*(1 if k<6 else -1)
        segs=[(1.5, V*ax if k%6<3 else O, W*ax if k%6>=3 else O)]
        r=run.run_scenario(mod,kin,dict(q0=q0,segs=segs),{})
        out.append(f"{'+-'[k>=6]}{'xyzXYZ'[k%6]}:{r['progress']:.2f}/{r['off']:.2f}")
    print(sv.split('/')[-1],' '.join(out))
