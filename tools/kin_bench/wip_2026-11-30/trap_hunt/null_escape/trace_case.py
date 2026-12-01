#!/usr/bin/env python3
"""Tick-by-tick trace of one trapfind case.  usage: trace_case.py <id> [solver.py] [--params json] [--every N]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SP, 'bench'))
from kin import ArmKin, rot_log  # noqa
import run as benchrun  # noqa

cid = int(sys.argv[1])
path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith('.py') else os.path.join(SP, 'cands/null_escape/solver.py')
params = json.loads(sys.argv[sys.argv.index('--params') + 1]) if '--params' in sys.argv else {}
every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 5
db = json.load(open(os.path.join(SP, 'trap', 'cases.json')))
c = next(x for x in db['cases'] if x['id'] == cid)
q = np.array(db['configs'][c['cfg']]['q0'], float)
kin = ArmKin()
mod = benchrun.load_solver(path)
S = mod.make_solver(kin, 0.01, **params)
S.reset(q.copy())
Rw = kin.R_world_base
tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
WT = np.array([1, 1, 1, .25, .25, .25])
print(f'case {cid} cfg {c["cfg"]} {c["cat"]} {c["cmd"]} label {c["label"]}/{c["label_strict"]} p1={c["progress1"]} off1={c["off1"]} '
      f'near={c["near_limit"]} lim_active_1st={c["lim_active_1st"]} pf={c["reach_lim"]["path_frac"]} past={c["reach_rel"]["past_limits"]}')
print('q0', np.round(q, 3), ' lo', np.round(kin.lower, 2), ' hi', np.round(kin.upper, 2))
cmd = np.zeros(6)
A = O = C = 0.0
for t in range(100):
    cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
    if hasattr(S, 'info'):
        S.info = {}
    qn = np.asarray(S.step(q.copy(), cmd.copy()), float)
    Ta, Tb = kin.fk(q), kin.fk(qn)
    xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
    wa, wc = WT * xa, WT * cmd
    nc = np.linalg.norm(wc); ch = wc / nc
    al = wa @ ch; of = np.linalg.norm(wa - al * ch)
    A += al; O += of; C += nc
    sv = np.linalg.svd(WT[:, None] * kin.jacobian(q), compute_uv=False)
    if t % every == 0 or t == 99:
        info = getattr(S, 'info', {})
        ks = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != 'probes'}
        print(f't={t:3d} al/c={al / nc:+.3f} off/c={of / nc:.3f} qd={np.round((qn - q) / .01, 3)} smin={sv[-1]:.4f} {ks}')
    q = qn
print('q_final', np.round(q, 3), f'progress {A / C:.3f} off {O / C:.3f}')
