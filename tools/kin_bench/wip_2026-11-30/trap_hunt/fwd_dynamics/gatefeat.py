"""Gate features at q0: whole-arm lost fraction, wrist-only lost, chosen swing d, q5."""
import json, math, sys
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
from kin import ArmKin
import run as benchrun, trapfind as tf
kin = ArmKin(); mod = benchrun.load_solver(S + '/cands/fwd_dynamics/solver.py'); sv = mod.make_solver(kin, .01)
db = json.load(open(S + '/trap/cases.json'))
W = np.diag([1, 1, 1, .25, .25, .25])
for grp, ids in (('trap', [13, 1525, 1592, 1593, 1596, 1597, 1810, 1811, 1950, 1973, 2749]), ('regr', [115, 117, 661, 1309, 2565, 2744, 2517, 645, 1815, 764])):
    for cid in ids:
        c = db['cases'][cid]; q = np.array(db['configs'][c['cfg']]['q0'])
        cb = tf.world_to_base(kin, np.array(c['v_world']), np.array(c['w_world']))
        Jw = W @ kin.jacobian(q); cw = W @ cb
        U, s, _ = np.linalg.svd(Jw); a = U.T @ (cw / np.linalg.norm(cw))
        l = [round(1 - float(np.sum(s * s / (s * s + lam * lam) * a * a)), 2) for lam in (0.02, 0.05)]
        sv.reset(q); R, p, J, fr = sv.fk.fk_jac(q)
        sv._wrist_torque(q, np.zeros(6), fr[0], cb[3:])
        print(grp, cid, c['cmd'], 'q5=%+.2f' % q[4], 'armlost', l, sv.dbg, 'smin=%.3f' % s[-1])
