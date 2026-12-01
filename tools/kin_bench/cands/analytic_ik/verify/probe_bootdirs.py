"""From the boot pose q=0, command each of 12 world axis directions (1.5 s, full stick) from a fresh reset.
Compare analytic_ik vs dls_baseline. Also linear-program feasibility of the direction at q=0 given J2<=0, J3>=0."""
import numpy as np
from vtools import *
from scipy.optimize import linprog
kin = ArmKin(); mod = load()
dls = run.load_solver(os.path.join(ROOT, 'bench', 'solvers', 'dls_baseline.py'))
Rw = kin.R_world_base
V, W = 0.15, 0.5
J = WT @ kin.jacobian(np.zeros(6))
rows = []
for kind in ('v', 'w'):
    for ax in range(3):
        for sg in (1, -1):
            e = np.zeros(3); e[ax] = sg
            vw, ww = (V * e, np.zeros(3)) if kind == 'v' else (np.zeros(3), W * e)
            segs = [(1.5, vw, ww)]
            r = []
            for m in (mod, dls):
                T = traced(m, kin, np.zeros(6), segs)
                S = seg_summary(T, kin)[0]
                r.append((S['prog'], S['off']))
            # LP: can we produce the direction with first-order joint motion respecting J2<=0,J3>=0?  max t s.t. J dq = t c, |dq|<=1
            c = WT @ np.r_[Rw.T @ vw, Rw.T @ ww]; c = c / np.linalg.norm(c)
            A_eq = np.hstack([J, -c[:, None]]); b_eq = np.zeros(6)
            bounds = [(-1, 1), (-1, 0), (0, 1), (-1, 1), (-1, 1), (-1, 1), (0, None)]
            lp = linprog(np.r_[np.zeros(6), -1.0], A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
            feas = -lp.fun if lp.status == 0 else float('nan')
            nm = f"{'+' if sg > 0 else '-'}{kind}{'xyz'[ax]}"
            print(f'{nm}: analytic prog/off={r[0][0]:.3f}/{r[0][1]:.3f}   dls={r[1][0]:.3f}/{r[1][1]:.3f}   first-order feasible gain={feas:.3f}')
