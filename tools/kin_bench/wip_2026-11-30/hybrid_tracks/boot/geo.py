import sys, numpy as np
ROOT='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT+'/bench')
from kin import ArmKin
kin=ArmKin(); Rw=kin.R_world_base
for q in ([0,0,0,0,0,0],[0,0,0.5,0,0,0],[0,-0.5,0,0,0,0],[0,-0.5,0.5,0,0,0],[0,-1.7,0.969,0,0,0]):
    q=np.array(q,float); T,z,p=kin.frames(q)
    wc=p[4]; 
    print('q',q[:3],'wc world',np.round(Rw@wc,3),'ee world',np.round(Rw@T[:3,3],3))
    for j in (0,1,2):
        d=np.cross(z[j],wc-p[j]); print('  J%d wc vel world (per +1 rad/s)'%(j+1),np.round(Rw@d,3))
print('lims',kin.lower,kin.upper)
