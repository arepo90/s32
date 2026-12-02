"""Trace one trap case. usage: case.py solver.py id [params]"""
import sys, os, json
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'trap'))
import gates, trapfind as tf
from kin import ArmKin
import run as benchrun
from scipy.optimize import lsq_linear
kin = ArmKin()
m = gates.load(sys.argv[1]); cid = int(sys.argv[2]); p = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
db = json.load(open(os.path.join(ROOT, 'trap/cases.json'))); cf = db['configs']; c = {c['id']: c for c in db['cases']}[cid]
q0 = np.array(cf[c['cfg']]['q0']); print('q0', np.round(q0, 4), c['cmd'], c['label'], c['label_strict'])
Rw = kin.R_world_base
tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])

J = kin.jacobian(q0) if hasattr(kin, 'jacobian') else None
if J is not None:
    Jw = tf.WT @ J; cw = tf.WT @ tgt * 0.1
    lb = np.maximum(-kin.vmax * 0.1, kin.lower - q0); ub = np.minimum(kin.vmax * 0.1, kin.upper - q0)
    r = lsq_linear(Jw, cw, bounds=(lb, ub)); print('first-order dq/0.1s', np.round(r.x, 3))
S = m.make_solver(kin, 0.01, **p); S.reset(q0.copy()); q = q0.copy(); cmd = np.zeros(6)
for k in range(100):
    cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)])
    qn = S.step(q.copy(), cmd)
    if k % 10 == 0 or k < 3:
        d = S.diag if hasattr(S, 'diag') else S.info
        print(k, np.round(qn, 4), 'qd', np.round((qn - q) / 0.01, 3), {kk: (round(float(vv), 3) if isinstance(vv, (int, float)) else None) for kk, vv in d.items() if kk in ('u', 's_l', 's_a', 'gate', 'sh', 'boot')})
    q = qn
sc = dict(q0=list(q0), segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])), (0.7, np.array(c['v_world']), np.array(c['w_world']))])
print('progress', benchrun.run_scenario(m, kin, sc, p)['progress'])
