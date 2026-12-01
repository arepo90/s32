import sys, numpy as np
sys.path.insert(0,'bench')
from kin import ArmKin
k=ArmKin()
np.set_printoptions(precision=4, suppress=True)
W=np.diag([1,1,1,.25,.25,.25])
for i in range(6):
    print(i, k.axes[i], k.origins[i][:3,3], np.round(k.origins[i][:3,:3],4).tolist())
def sv(q): return np.linalg.svd(W@k.jacobian(np.array(q,float)),compute_uv=False)
for q in [[0]*6,[0,-1.7,0.969,0,-0.9,0],[0,-1.7,.969,0,0.5,0],[0,-0.74,1.34,0,.7,0]]:
    T=k.fk(np.array(q,float)); print(q, 'ee',T[:3,3],'wc',k.wrist_center(np.array(q,float)),'sv',sv(q))
# q3 scan
for q3 in np.linspace(0,3.49,15):
    print('q3',round(q3,3), sv([0,-1.7,q3,0,0.9,0]))
# q at zero: jacobian
J=k.jacobian(np.zeros(6)); print(J)
U,S,Vt=np.linalg.svd(W@J); print(S); print('null',Vt[-1]); print('lost',U[:,-1])
