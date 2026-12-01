import sys, json, numpy as np
sys.path.insert(0,'..'); sys.path.insert(0,'../../bench')
import gates
from kin import rot_log
kin=gates.ArmKin(); mod=gates.load(sys.argv[1]); params=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
q0=np.zeros(6) if len(sys.argv)<=3 else np.array(json.loads(sys.argv[3]),float)
seg=[(2.0,gates.O,gates.WR*gates.Z)]
Q,C=gates.episode(mod,kin,q0,seg,params)
T0=kin.fk(Q[0]); Rw=kin.R_world_base
for k in range(0,len(Q),10):
    T=kin.fk(Q[k]); dp=Rw@(T[:3,3]-T0[:3,3]); rv=Rw@rot_log(T[:3,:3]@T0[:3,:3].T)
    print(f't {k*0.01:4.2f} q {np.round(Q[k],3)} dp {np.round(dp,3)} rot {np.round(rv,3)}')
print(gates.metrics(kin,Q,C))
