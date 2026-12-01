"""Per-tick trace of one trapfind case on the instrumented analytic_ik copy.
usage: python3 trace.py <case_id> [every=5] [solver=solver_dbg.py] [ticks=100]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
sys.path.insert(0, os.path.join(SP, 'trap'))
from kin import ArmKin, rot_log  # noqa: E402
import run as benchrun  # noqa: E402
import trapfind as tf  # noqa: E402

np.set_printoptions(precision=3, suppress=True, linewidth=200)
cid = int(sys.argv[1])
every = int(sys.argv[2]) if len(sys.argv) > 2 else 5
spath = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'solver_dbg.py')
nt = int(sys.argv[4]) if len(sys.argv) > 4 else 100
db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
c = db['cases'][cid]
q0 = np.array(db['configs'][c['cfg']]['q0'])
kin = ArmKin()
mod = benchrun.load_solver(spath)
print(f"case {cid} cfg {c['cfg']} {c['cat']} {c['cmd']} label {c['label']}/{c['label_strict']} p1={c['progress1']} off1={c['off1']} "
      f"near={c['near_limit']} pf={c['reach_lim']['path_frac']} dq={c['reach_lim']['dq_inf']}")
print('q0', q0, ' lo-dist', q0 - kin.lower, ' hi-dist', kin.upper - q0)
print('reach q*', c['reach_lim']['q_star'], ' rel past', c['reach_rel']['past_limits'])
# oracle first-order dq
Rw = kin.R_world_base
v, w = np.array(c['v_world']), np.array(c['w_world'])
tgt = np.concatenate([Rw.T @ v, Rw.T @ w])
Jw = tf.WT @ kin.jacobian(q0)
vb = kin.vmax * tf.H
p1, o1, dq1 = tf.first_order(Jw, tf.WT @ tgt, np.maximum(-vb, kin.lower - q0), np.minimum(vb, kin.upper - q0))
print('oracle dq1 (0.1s)', dq1, 'p1', round(p1, 3), 'o1', round(o1, 3))
s = mod.make_solver(kin, 0.01)
s.reset(q0.copy())
q = q0.copy()
cmd = np.zeros(6)
WT = tf.WT
tot_c = tot_a = 0.0
for k in range(nt):
    cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
    qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
    Ta, Tb = kin.fk(q), kin.fk(qn)
    xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]), rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
    wa, wc = WT @ xa, WT @ cmd * 0.01
    nc = np.linalg.norm(wc)
    al = float(wa @ wc) / nc if nc > 0 else 0
    tot_c += nc
    tot_a += al
    if k % every == 0 or k == nt - 1:
        d = getattr(s, 'dbg', {})
        dd = {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items() if kk != 'v_pre_acc'}
        print(f"t={k:3d} prog/tick={al / nc if nc else 0:+.3f} cum={tot_a / tot_c:+.3f} dq={qn - q} q={qn} {dd}")
    q = qn
print('final q', q, 'progress', tot_a / tot_c)
