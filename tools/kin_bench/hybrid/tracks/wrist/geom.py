import sys, numpy as np
sys.path.insert(0,'../../bench')
from kin import ArmKin
kin=ArmKin(); Rw=kin.R_world_base
for q in ([0]*6,[0,-0.3,0.4,0,0,0],[0,-0.6,0.8,0,0,0]):
    T,z,p=kin.frames(np.array(q,float)); pe=T[:3,3]; wc=p[4]
    print('q',q)
    for i in range(6): print(f' z{i+1} {np.round(Rw@z[i],3)} p {np.round(Rw@p[i],3)}')
    print(' wc',np.round(Rw@wc,3),' pe',np.round(Rw@pe,3))
    Ja=np.array([Rw@np.cross(z[i],wc-p[i]) for i in range(3)]).T
    print(' Ja(world, cols=J1..3)\n',np.round(Ja,3))
