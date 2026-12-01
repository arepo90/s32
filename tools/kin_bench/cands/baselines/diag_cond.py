import sys, numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin
import scenarios
kin = ArmKin()
W = np.diag([1,1,1,.25,.25,.25])
def info(q):
    J = kin.jacobian(np.asarray(q,float))
    s = np.linalg.svd(J, compute_uv=False); sw = np.linalg.svd(W@J, compute_uv=False)
    return s[0]/s[-1], s, sw[-1]
for n, sc in scenarios.build(kin).items():
    c, s, swm = info(sc['q0'])
    print(f'{n:22s} cond={c:9.1f}  sv={np.round(s,3)} wsmin={swm:.3f}')
rng = np.random.default_rng(0)
C = []; Sw=[]
for i in range(20000):
    q = rng.uniform(kin.lower, kin.upper); c, s, swm = info(q); C.append(c); Sw.append(swm)
C = np.array(C); Sw=np.array(Sw)
print('frac cond>17', np.mean(C>17), 'cond>30', np.mean(C>30), 'cond>43', np.mean(C>43), 'median', np.median(C))
print('frac wsmin<0.03', np.mean(Sw<0.03), 'frac wsmin<0.05', np.mean(Sw<0.05))
# correlation: among cond>30, weighted smin
print('wsmin among cond>30 percentiles', np.percentile(Sw[C>30],[10,50,90]))
print('cond among wsmin>0.08 percentiles', np.percentile(C[Sw>0.08],[10,50,90,99]))
