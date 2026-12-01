"""Step-by-step trace of one trap case for a decoupled_wrist solver file.
usage: trace.py <solver.py> <case_id> [nprint]"""
import json, sys, math
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
from kin import ArmKin, rot_log
import run as br
import trapfind as tf
np.set_printoptions(precision=3, suppress=True, linewidth=200)
kin = ArmKin()
mod = br.load_solver(sys.argv[1])
cid = int(sys.argv[2]); npr = int(sys.argv[3]) if len(sys.argv) > 3 else 12
db = json.load(open(S + '/trap/cases.json'))
c = db['cases'][cid]; q0 = np.array(db['configs'][c['cfg']]['q0'])
print('case', cid, c['cat'], c['cmd'], c['label'], c['label_strict'], 'p1', c['progress1'], 'off1', c['off1'], 'near', c['near_limit'], 'lim1', c['lim_active_1st'])
print('q0', q0)
print('reach_lim', c['reach_lim'])
sol = mod.make_solver(kin, br.DT)
Rw = kin.R_world_base
tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
# oracle first-order dq
Jw = tf.WT @ kin.jacobian(q0); cw = tf.WT @ tgt
vb = kin.vmax * tf.H
p1, o1, dq1 = tf.first_order(Jw, cw, np.maximum(-vb, kin.lower - q0), np.minimum(vb, kin.upper - q0))
print('oracle dq1/H', dq1 / tf.H, 'p1', round(p1, 3), 'off1', round(o1, 3))
sol.reset(q0); q = q0.copy(); cmd = np.zeros(6)
# instrument
orig = sol._qd_des
def wrapped(q, tw):
    out = orig(q, tw); sol._last = out; return out
sol._qd_des = wrapped
tot_al = tot_c = 0
for k in range(100):
    cmd = np.concatenate([br.ramp(cmd[:3], tgt[:3], br.A_LIN), br.ramp(cmd[3:], tgt[3:], br.A_ANG)])
    qn = np.asarray(sol.step(q.copy(), cmd.copy()), float)
    qd_des, blo, bhi = sol._last
    J = tf.WT @ kin.jacobian(q); wc = tf.WT @ cmd; nc = np.linalg.norm(wc)
    xa = tf.WT @ kin.jacobian(q) @ ((qn - q) / br.DT)
    al = xa @ wc / nc / nc
    tot_al += al; tot_c += 1
    if k < npr or k % 10 == 0:
        d = sol.dbg
        ia, iw = d.get('ia'), d.get('iw')
        print(f"k={k:3d} along={al:+.3f} gate={d.get('gate')} mu={d.get('mu')} cos={d.get('cos', float('nan')):+.3f} ovr={d.get('override')} "
              f"lockA={None if ia is None else ia['locked'].astype(int)} lockW={None if iw is None else iw['locked'].astype(int)} "
              f"qd_des={qd_des} blo={blo} bhi={bhi}")
    q = qn
print('mean along', tot_al / tot_c, 'q_final', q)
