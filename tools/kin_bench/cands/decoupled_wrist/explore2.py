import sys, numpy as np
sys.path.insert(0,'bench')
from kin import ArmKin
k=ArmKin()
rng=np.random.default_rng(0)
S=[]
for i in range(20000):
    q=rng.uniform(k.lower,k.upper)
    T,z,p=k.frames(q); wc=p[4]
    Ja=np.array([np.cross(z[i],wc-p[i]) for i in range(3)]).T
    s=np.linalg.svd(Ja,compute_uv=False)
    S.append((s[-1], abs(q[2]-2.9727), np.linalg.norm(np.cross(z[0],wc-p[0])), q[2]))
S=np.array(S)
print('frac arm smin<0.03',np.mean(S[:,0]<0.03))
m=S[:,1]>0.25
print('frac arm smin<0.03 with |q3-q3*|>0.25',np.mean(S[m,0]<0.03), 'shoulder r<0.03 frac', np.mean(S[:,2]<0.03))
print('q3>q3* frac', np.mean(S[:,3]>2.9727))
