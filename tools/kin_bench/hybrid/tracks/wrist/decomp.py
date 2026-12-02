import sys, numpy as np
sys.path.insert(0,'../../bench')
from kin import ArmKin
import scenarios
kin=ArmKin(); Rw=kin.R_world_base
V,WR=scenarios.V,scenarios.W
X,Y,Z=np.eye(3);O=np.zeros(3)
def dec(q,tw):
    T,z,p=kin.frames(np.array(q)); pe=T[:3,3]; wc=p[4]
    v,w=tw[:3],tw[3:]
    vwc=v-np.cross(w,pe-wc)
    Ja=np.array([np.cross(z[i],wc-p[i]) for i in range(3)]).T
    qa=np.linalg.solve(Ja,vwc)
    ww=w-z[:3].T@qa
    a4,a5=z[3],z[4]; n=np.cross(a4,a5); n/=np.linalg.norm(n)
    return qa, ww, ww@a4, ww@a5, ww@n
for q in ([0,-1.7,0.969,0,0.02,0],[0,0,0,0,0,0]):
  print('q',q, 'a4',np.round(Rw@kin.frames(np.array(q,float))[1][3],3),'a5',np.round(Rw@kin.frames(np.array(q,float))[1][4],3))
  for nm,(v,w) in zip(('ty','rz','rx','-tz'),((V*Y,O),(O,WR*Z),(O,WR*X),(-V*Z,O))):
    tw=np.concatenate([Rw.T@v,Rw.T@w])
    qa,ww,c4,c5,cn=dec(q,tw)
    Wn=np.linalg.norm(np.concatenate([tw[:3],0.25*tw[3:]]))
    print(f'{nm:3s} qa {np.round(qa,3)} w_wrist a4 {c4:+.3f} a5 {c5:+.3f} n {cn:+.3f}  |Wtw| {Wn:.3f} lostfrac(W) {0.25*abs(cn)/Wn:.3f}')
print('--- svd')
Wm=np.array([1,1,1,.25,.25,.25])
for q in ([0,-1.7,0.969,0,0.0,0],[0,-1.7,0.969,0,0.02,0]):
  J=kin.jacobian(np.array(q,float)) if hasattr(kin,'jacobian') else None
  T,z,p=kin.frames(np.array(q,float)); pe=T[:3,3]
  J=np.vstack([np.cross(z,pe-p).T, z.T])
  U,S,Vt=np.linalg.svd(Wm[:,None]*J)
  print('S',np.round(S,4),'umin',np.round(U[:,-1],3),'vmin',np.round(Vt[-1],3))
  for nm,(v,w) in zip(('ty','rz','rx','-tz'),((V*Y,O),(O,WR*Z),(O,WR*X),(-V*Z,O))):
    tw=np.concatenate([Rw.T@v,Rw.T@w]); c=Wm*tw
    f=abs(U[:,-1]@c)/np.linalg.norm(c)
    print(nm, 'lost frac',round(f,3),'drop-progress',round(1-f*f,3))
