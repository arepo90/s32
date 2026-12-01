import sys, numpy as np
sys.path.insert(0,'bench')
from kin import ArmKin
k=ArmKin()
np.set_printoptions(precision=4, suppress=True)
for i,(o,a) in enumerate(zip(k.origins,k.axes)):
    print(i, o[:3,3], a, np.round(o[:3,:3],3).tolist())
def info(q):
    q=np.asarray(q,float)
    T,z,p=k.frames(q)
    wc=p[4]; d=T[:3,3]-wc
    Ja=np.array([np.cross(z[i],wc-p[i]) for i in range(3)]).T
    n=np.cross(z[3],z[4]); 
    print('q',q,'wc',wc,'|d|',np.linalg.norm(d),'z3.z4',z[3]@z[4],'z3.z5',z[3]@z[5],'z4.z5',z[4]@z[5],'n.z5',n@z[5])
    print('  svd Ja',np.linalg.svd(Ja,compute_uv=False),'dist wc-J2',np.linalg.norm(wc-p[1]),'wc dist to J1 axis',np.linalg.norm(np.cross(z[0],wc-p[0])))
for q in [[0]*6,[0,-1.7,0.969,0,-0.9,0],[0,-0.74,1.34,0,0.7,0],[0,-1.7,2.9727,0,0,0],[0,-1.7,0.0,0,0.3,0],[0,-1.7,3.49,0,0,0]]:
    info(q)
# find stretch q3: maximize |wc - p2|
qs=np.linspace(0,3.49,3491)
r=[np.linalg.norm(k.frames(np.array([0,-1,x,0,0,0]))[2][4]-k.frames(np.array([0,-1,x,0,0,0]))[2][1]) for x in qs]
print('stretch q3',qs[np.argmax(r)],max(r),'fold q3',qs[np.argmin(r)],min(r))
