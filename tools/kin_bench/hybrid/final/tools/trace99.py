import importlib.util, json, sys, math
import numpy as np
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench')
from kin import ArmKin
def load(p, n):
    sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
k = ArmKin()
H = load(SP + '/holdout/holdout_scenarios.py', 'h').build(k)['random_holdout_boot']
mod = load(sys.argv[1] if len(sys.argv) > 1 else SP + '/hybrid/merged/solver.py', 'x')
p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
s = mod.make_solver(k, 0.01, **p); q = np.zeros(6); s.reset(q.copy())
Rw = k.R_world_base; cmd = np.zeros(6); t = 0
def ramp(c, tg, a):
    d = tg - c; n = np.linalg.norm(d); return tg.copy() if n <= a * .01 else c + d * (a * .01 / n)
for si, (dur, v, w) in enumerate(H['segs']):
    tgt = np.concatenate([Rw.T @ np.asarray(v), Rw.T @ np.asarray(w)])
    bl = []
    q_s = q.copy()
    for _ in range(int(round(dur / .01))):
        cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.)])
        q = s.step(q.copy(), cmd.copy()); bl.append(s.diag.get('boot', 0)); t += 1
    print(si, round(dur, 2), 'v', np.round(v, 2), 'w', np.round(w, 2), 'q0', np.round(q_s[:3], 2), '->', np.round(q[:3], 2), 'boot max %.2f mean %.2f' % (max(bl), np.mean(bl)))
