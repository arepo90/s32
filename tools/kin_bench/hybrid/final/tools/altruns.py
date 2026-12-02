"""count alternating-qdd runs in dig2's J1-pinned push (300 ticks) and dig3's scenario window. python3 altruns.py '{params}'"""
import json, sys
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
import numpy as np
from chatter import runs, MODS, KIN, DT
from hwlib import READY, V, WR
p = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
q0 = READY.copy(); q0[0] = KIN.upper[0]
J = KIN.jacobian(q0); tw = J[:, 0]; tw = tw / max(np.linalg.norm(tw[:3]) / V, np.linalg.norm(tw[3:]) / WR)
s = MODS['merged'].make_solver(KIN, DT, **p); s.reset(q0.copy()); q = q0.copy(); Q = [q]
for k in range(300):
    q = s.step(q.copy(), tw); Q.append(q)
Q = np.array(Q); qdd = np.diff(np.diff(Q, axis=0) / DT, axis=0) / DT
r = runs(qdd)
print('dig2 J1-pinned push: runs', len(r), 'ticks', sum(x[2] for x in r), r[:4], 'max qdd', round(float(np.abs(qdd).max()), 1))
