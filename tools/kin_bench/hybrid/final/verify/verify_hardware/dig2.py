#!/usr/bin/env python3
"""J1 pinned at +limit, stick pushing J1 further (twist = J column 1): J4 rate trace while the
graft-#2 stop / creep budget engages. Prints per-tick qd4, fstop, cb_acc, pinned list."""
import sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import KIN, DT, V, WR, READY  # noqa
from adv import MODS  # noqa
M = MODS['merged']
q0 = READY.copy(); q0[0] = KIN.upper[0]
J = KIN.jacobian(q0); tw = J[:, 0]; tw = tw / max(np.linalg.norm(tw[:3]) / V, np.linalg.norm(tw[3:]) / WR)
params = eval(sys.argv[1]) if len(sys.argv) > 1 else {}
s = M.make_solver(KIN, DT, **params); s.reset(q0.copy()); q = q0.copy(); qp = q.copy(); qdp = np.zeros(6)
for k in range(300):
    qn = s.step(q.copy(), tw)
    qd = (qn - q) / DT
    if 200 <= k <= 262:
        print(k, 'qd', np.round(qd, 3), 'qdd4', round((qd[3] - qdp[3]) / DT, 1), 'f', round(s._fstop, 4), 'g', round(s._g_stop, 3),
              'cb', round(s.cb_acc, 4), 'u', round(s.diag['u'], 3), 'pin', s._pin, 'resp', round(s._resp, 3))
    qdp = qd; q = qn
