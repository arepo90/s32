"""Step-by-step trace of one trapfind case through a qp_dik-style solver.

usage: python3 trace.py <case_id> [solver.py] [--every N] [--params '{}'] [--dur 1.0]
Prints per tick: command along-progress ratio, s_l/s_a, u, gate, active bounds, qd, q.
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TRAP = os.path.dirname(HERE)
sys.path.insert(0, TRAP)
import trapfind as tf  # noqa
import run as benchrun  # noqa
from kin import ArmKin, rot_log  # noqa

ap = argparse.ArgumentParser()
ap.add_argument('cid', type=int)
ap.add_argument('solver', nargs='?', default=os.path.join(os.path.dirname(TRAP), 'cands/qp_dik/solver.py'))
ap.add_argument('--every', type=int, default=5)
ap.add_argument('--params', default='{}')
ap.add_argument('--dur', type=float, default=1.0)
a = ap.parse_args()

db = json.load(open(os.path.join(TRAP, 'cases.json')))
c = [x for x in db['cases'] if x['id'] == a.cid][0]
q = np.array(db['configs'][c['cfg']]['q0'])
kin = ArmKin()
mod = benchrun.load_solver(a.solver)
S = mod.make_solver(kin, 0.01, **json.loads(a.params))
S.reset(q.copy())
Rw = kin.R_world_base
tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
WT = np.diag([1, 1, 1, .25, .25, .25])
print(f"case {a.cid} cfg {c['cfg']} {c['cat']} cmd {c['cmd']} label {c['label']}/{c['label_strict']} p1={c['progress1']} "
      f"dq_reach={c['reach_lim']['dq_inf']} past={c['reach_rel'].get('past_limits')} q*={c['reach_lim']['q_star']}")
print('q0', np.round(q, 4).tolist(), 'near', c['near_limit'], 'lim_active_1st', c['lim_active_1st'])
cmd = np.zeros(6)
tot_c = tot_a = tot_o = 0.0
for k in range(int(round(a.dur / 0.01))):
    cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
    lbub = S._bounds(q) if hasattr(S, '_bounds') else (None, None)
    qn = np.asarray(S.step(q.copy(), cmd.copy()), float)
    Ta, Tb = kin.fk(q), kin.fk(qn)
    xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
    wa, wc = WT @ xa, WT @ cmd
    nc = np.linalg.norm(wc)
    al = float(wa @ wc) / nc
    of = float(np.linalg.norm(wa - al * wc / nc))
    tot_c += nc; tot_a += al; tot_o += of
    if k % a.every == 0 or k < 3:
        inf = getattr(S, 'info', {})
        lb, ub = lbub
        binds = []
        qd = (qn - q) / .01
        if lb is not None:
            for i in range(6):
                if ub[i] < 1.4 and qd[i] > ub[i] - 1e-6:
                    binds.append(f'J{i+1}^{ub[i]:.2f}')
                if lb[i] > -1.4 and qd[i] < lb[i] + 1e-6:
                    binds.append(f'J{i+1}v{lb[i]:.2f}')
        print(f"t={k*.01:.2f} |c|={nc:.3f} along={al/nc:+.2f} off={of/nc:.2f} sl={inf.get('s_l', 0):.2f} sa={inf.get('s_a', 0):.2f} "
              f"u={inf.get('u', 0):.2f} gate={inf.get('gate', 0):.2f} rsw={inf.get('r_sw', 0):+.2f} smin={inf.get('smin', 0):.3f} "
              f"bind={','.join(binds) or '-'} qd={np.round(qd, 2).tolist()} q={np.round(qn, 3).tolist()}")
    q = qn
print(f'progress {tot_a / tot_c:.3f} off {tot_o / tot_c:.3f}')
