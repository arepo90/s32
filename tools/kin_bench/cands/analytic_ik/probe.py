"""Probe projected-IK candidates at a state. python3 cands/analytic_ik/probe.py q0..q5 twist0..5"""
import sys, os
sys.path.insert(0, 'bench'); sys.path.insert(0, 'cands/analytic_ik')
import numpy as np
from kin import ArmKin
import solver as S
k = ArmKin(); sv = S.make_solver(k, 0.01)
v = [float(x) for x in sys.argv[1:]]
q = np.array(v[:6]); tw = np.array(v[6:12])
sv.reset(q)
R, p = sv.fk.fk(q.tolist())
lw, cw, nc = sv._lead(R, p, tw)
ch = cw / nc
l = (lw / sv.W).tolist()
Rt = S.mmul(S.rexp(l[3:]), R); pt = [p[i] + l[i] for i in range(3)]
qs, cl = sv.ik.solve(Rt, pt, q.tolist())
print('clamped', cl)
for name, qc in [('refit', qs), ('clip', sv.ik.q_clip)]:
    if qc is None: continue
    m = sv._motion(R, p, qc)
    al = m @ ch; off = np.sqrt(max(m @ m - al * al, 0))
    print(f'{name:6s} dq={np.round(np.array(qc)-q,5)} al/|req|={al/np.linalg.norm(lw):.3f} off/|req|={off/np.linalg.norm(lw):.3f} gain={sv._gain(m, ch, lw):.3f}')
