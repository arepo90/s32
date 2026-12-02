import json, sys
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_traps')
import numpy as np
from common import load, kin, gates, MERGED, met
import trapfind as tf
q0 = np.array(json.loads(sys.argv[1])); cn = sys.argv[2]
mod = load(MERGED)
for P in json.loads(sys.argv[3]):
    v, w = tf.command_world(kin, q0, cn)
    s = mod.make_solver(kin, 0.01, **P); q = q0.copy(); s.reset(q.copy())
    Rw = kin.R_world_base; cmd = np.zeros(6); tgt = np.concatenate([Rw.T @ v, Rw.T @ w]); p0 = Rw @ kin.fk(q)[:3, 3]
    vh = v / max(np.linalg.norm(v), 1e-9); out = []
    for t in range(200):
        cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)])
        q = s.step(q.copy(), cmd.copy())
        if t % 25 == 24:
            D = Rw @ kin.fk(q)[:3, 3] - p0
            out.append('t%.2f along %.1f perp %.1f lvl %.2f acc %.3f q23 %s' % ((t + 1) * .01, 100 * D @ vh, 100 * np.linalg.norm(D - (D @ vh) * vh), s.bu_lvl, getattr(s, 'bu_acc', 0), np.round(q[1:3], 2)))
    print(json.dumps(P)); print('\n'.join(out))
