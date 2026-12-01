#!/usr/bin/env python3
"""Time-resolved probes with own metrics (no 0.01 command threshold)."""
import os, sys
import numpy as np
ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run
from kin import ArmKin, rot_log
SOLVER = sys.argv[1] if len(sys.argv) > 1 else 'cands/qp_dik/solver.py'
kin = ArmKin(); mod = run.load_solver(SOLVER)
Rw = kin.R_world_base; WT = np.array([1, 1, 1, .25, .25, .25])
def lost_base(q):
    z = kin.frames(np.asarray(q, float))[1]; n = np.cross(z[3], z[4]); return n / np.linalg.norm(n)

def roll(name, q0, tw_base, T, report=0.5, dt=0.01):
    s = mod.make_solver(kin, dt); q = np.asarray(q0, float); s.reset(q.copy())
    T0 = kin.fk(q); cum_al = cum_off = cum_cmd = 0.0; qdmax = 0.0; win = []
    c = WT * tw_base; nc = np.linalg.norm(c); ch = c / nc
    p0 = T0[:3, 3].copy()
    for k in range(int(T / dt)):
        qn = s.step(q.copy(), tw_base.copy()); Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt])
        w = WT * xa; al = w @ ch; of = np.linalg.norm(w - al * ch)
        cum_al += al * dt; cum_off += of * dt; cum_cmd += nc * dt
        qd = np.abs(qn - q) / dt; qdmax = max(qdmax, qd.max()); win.append(qd.max())
        q = qn
        if (k + 1) % int(report / dt) == 0:
            print(f'  {name:22s} t={((k+1)*dt):4.1f} prog={cum_al/cum_cmd:6.3f} off={cum_off/cum_cmd:6.3f} '
                  f'qd_win_max={max(win):5.3f} |dp|={np.linalg.norm(kin.fk(q)[:3,3]-p0)*1000:6.1f}mm q={np.round(q,3)}')
            win = []
    return q

q = [0, -1.7, 0.969, 0, 0, 0]
n = lost_base(q)
for f in (0.01, 0.02, 0.05, 0.1):
    print(f'lost-axis stick {f*100:.0f}% at exact wrist singularity (0.5 rad/s full)')
    roll(f'lost{f}', q, np.concatenate([np.zeros(3), f * 0.5 * n]), 2.0)
print('translation +Y (world) 10% stick at q5=0.02  (slow_fine seg 0)')
roll('fineY', [0, -1.7, 0.969, 0, 0.02, 0], np.concatenate([Rw.T @ np.array([0, .015, 0]), np.zeros(3)]), 1.5)
print('translation +Y (world) 5% stick at q5=0.0')
roll('fineY5', [0, -1.7, 0.969, 0, 0.0, 0], np.concatenate([Rw.T @ np.array([0, .0075, 0]), np.zeros(3)]), 1.5)
print('translation +Y (world) 10% at READY (well conditioned) for comparison')
roll('fineYready', [0, -1.7, 0.969, 0, -0.9, 0], np.concatenate([Rw.T @ np.array([0, .015, 0]), np.zeros(3)]), 1.5)
print('boot pose, constant rotation about lost axis (base) 0.5 rad/s')
roll('boot_lost', [0] * 6, np.concatenate([np.zeros(3), 0.5 * lost_base([0] * 6)]), 3.0)
print('boot pose, constant world yaw 0.5 rad/s')
roll('boot_yaw', [0] * 6, np.concatenate([np.zeros(3), Rw.T @ np.array([0, 0, .5])]), 3.0)
print('J6 limit hold (roll about tool axis 0.5 rad/s for 10 s) from READY')
a6 = kin.frames(np.array([0, -1.7, 0.969, 0, -0.9, 0.]))[1][5]
roll('J6hold', [0, -1.7, 0.969, 0, -0.9, 0], np.concatenate([np.zeros(3), 0.5 * a6]), 10.0, report=1.0)
