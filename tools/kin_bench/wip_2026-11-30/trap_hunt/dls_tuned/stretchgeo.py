import sys, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench')
from kin import ArmKin
kin=ArmKin(); WT=np.diag([1,1,1,.25,.25,.25])
q=np.array([0,-1.7,2.9727,0,-0.9,0.])
_,z,p=kin.frames(q)
for d in [0,0.02,0.05,0.1,0.15,0.2,0.3]:
    qq=q.copy(); qq[2]=2.9727-d
    wc=kin.wrist_center(qq); _,z,p=kin.frames(qq)
    r=np.linalg.norm(wc-p[1])
    Jw=WT@kin.jacobian(qq); sv=np.linalg.svd(Jw,compute_uv=False)
    # radial speed per unit q3
    e=1e-6; q2=qq.copy(); q2[2]+=e; dr=(np.linalg.norm(kin.wrist_center(q2)-p[1])-r)/e
    print(f"bend {d:.2f}: |wc - J2 origin| = {r:.4f} m  smin_w={sv[-1]:.4f}  d r/d q3 = {dr:+.4f} m/rad")
