import sys, numpy as np
sys.path.insert(0,'bench')
from kin import ArmKin, rot_log
kin=ArmKin(); Rw=kin.R_world_base
np.set_printoptions(precision=3, suppress=True)
Wm=np.array([1,1,1,.25,.25,.25])
def JW(q):
    T,z,p=kin.frames(q); pe=T[:3,3]; J=np.vstack([np.cross(z,pe-p).T, z.T]); return Wm[:,None]*J, T
def F(q, ch, eps=0.02):
    Jw,_=JW(q); U,S,Vt=np.linalg.svd(Jw); a=U.T@ch; return float(np.sum(a**2*S**2/(S**2+eps**2))), S
q0=np.array([float(x) for x in sys.argv[1].split(',')])
c=np.concatenate([Rw.T@np.array([float(x) for x in sys.argv[2].split(',')]), np.zeros(3)])
if len(sys.argv)>3: c[3:]=Rw.T@np.array([float(x) for x in sys.argv[3].split(',')])
ch=Wm*c; ch/=np.linalg.norm(ch)
F0,S0=F(q0,ch); Jw,T0=JW(q0); U,S,Vt=np.linalg.svd(Jw)
print('F0',F0,'S',S, 'demand on modes', U.T@ch)
for j in range(6):
    for sgn in (1,-1):
        d=sgn*Vt[j]; row=[]
        for s in (0.05,0.1,0.2):
            qq=q0+s*d; Fq,Sq=F(qq,ch); T=kin.fk(qq)
            dx=Wm*np.concatenate([T[:3,3]-T0[:3,3], rot_log(T[:3,:3]@T0[:3,:3].T)]); prog=dx@ch/s
            row.append('s%.2f F%+.3f prog%+.3f smin%.3f'%(s,Fq-F0,prog,Sq[-1]))
        print(j,sgn,np.round(d,2),' | '.join(row))
for i in range(6):
    for sgn in (1,-1):
        d=np.zeros(6); d[i]=sgn; row=[]
        for s in (0.05,0.1,0.2):
            qq=q0+s*d; Fq,Sq=F(qq,ch); row.append('s%.2f F%+.3f smin%.3f'%(s,Fq-F0,Sq[-1]))
        print('e%d'%i,sgn,' | '.join(row))
