import sys; sys.path.insert(0,'bench')
import numpy as np, scenarios
from kin import ArmKin
k=ArmKin(); Rw=k.R_world_base; L=0.25; W=np.diag([1,1,1,L,L,L])
np.set_printoptions(precision=3, suppress=True)
scs=scenarios.build(k)
for n in ['boot_zero','wrist_lost_dir','wrist_lost_dir_exact','shoulder_pass','elbow_stretch']:
    sc=scs[n]; q=np.array(sc['q0'],float)
    J=W@k.jacobian(q); U,S,Vt=np.linalg.svd(J)
    print(n, 'q0',q,'S',S)
    print('  v_min',Vt[-1],' u_min',U[:,-1], ' v5', Vt[-2], 'u5',U[:,-2])
    for d,v,w in sc['segs']:
        c=W@np.concatenate([Rw.T@v,Rw.T@w])
        if np.linalg.norm(c)>0: print('   seg cmd modal comps', U.T@c/np.linalg.norm(c))
