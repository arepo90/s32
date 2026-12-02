import sys, numpy as np
sys.path.insert(0,'bench')
from kin import ArmKin
kin=ArmKin(); Rw=kin.R_world_base
np.set_printoptions(precision=3, suppress=True)
Wm=np.array([1,1,1,.25,.25,.25])
for q in ([0,-0.682207,1.34,0,0,0],[0,-2.3,2.9727,0,0,0],[0,0,0,0,0,0]):
    q=np.array(q,float); T,z,p=kin.frames(q)
    pe=T[:3,3]; J=np.vstack([np.cross(z,pe-p).T, z.T])
    U,S,Vt=np.linalg.svd(Wm[:,None]*J)
    print('q',q,'S',S)
    print(' wc',p[4],'pe',pe,'a1',z[0])
    for k in (4,5):
        print(' mode',k,'u',U[:,k],'v',Vt[k])
    cy=np.concatenate([Rw.T@np.array([0,.15,0]),np.zeros(3)])*Wm
    print(' cmd y in base (W)',cy, 'proj on u5,u4', U[:,5]@cy/np.linalg.norm(cy), U[:,4]@cy/np.linalg.norm(cy))
