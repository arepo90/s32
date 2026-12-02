"""P6: combination poses x 18 trapfind commands, merged vs base.
Each case: fresh solver, 1.5 s ramped command, 0.5 s release (gates.episode semantics, node reset not needed).
usage: p6_combos.py [solver_tag=path ...]   -> p6_combos.json"""
import json
import sys
import numpy as np
from common import load, kin, met, viol, MERGED, BASE, qdd_peak, gates
import trapfind as tf

Q3S = 2.97289
SH = [0.0, -0.682207, 1.34]          # wrist centre on the J1 axis (gates shoulder_wrist)
R = [0.0, -1.7, 0.969]
ST = [0.0, -1.9, Q3S]                # exact stretch
POSES = {
    # joint pinned + wrist singularity
    'wsing_J4hi':        R + [1.5708, 0.0, 0.0],
    'wsing_J4lo':        R + [-1.5708, 0.0, 0.0],
    'wsing_J6hi':        R + [0.0, 0.0, 1.5708],
    'wsing_J4hi_J6lo':   R + [1.5708, 0.0, -1.5708],
    'wsing_J2hi':        [0.0, 0.0, 1.2, 0.0, 0.0, 0.0],
    'wsing_J1hi':        [1.5708, -1.7, 0.969, 0.0, 0.0, 0.0],
    'wsing_J3lo':        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    'nearw_J4hi':        R + [1.5708, 0.03, 0.0],
    # exact stretch + straight wrist
    'stretch_wsing':     ST + [0.0, 0.0, 0.0],
    'stretch_wsing_J4':  ST + [0.8, 0.0, 0.0],
    'stretch_J5lo':      ST + [0.0, -1.5708, 0.0],
    'stretch_J2lo':      [0.0, -3.14159, Q3S, 0.0, -0.5, 0.0],
    'stretch_J1hi_wsing': [1.5708, -1.9, Q3S, 0.0, 0.0, 0.0],
    'stretch_far_wsing': [0.0, -1.9, Q3S + 0.02, 0.0, 0.0, 0.0],
    # shoulder axis + J4 limit
    'sh_J4hi':           SH + [1.5708, -0.5, 0.0],
    'sh_J4lo':           SH + [-1.5708, -0.5, 0.0],
    'sh_J4hi_wsing':     SH + [1.5708, 0.0, 0.0],
    'sh_J5lo':           SH + [0.0, -1.5708, 0.0],
    'sh_J1hi':           [1.5708] + SH[1:] + [0.0, -0.5, 0.0],
    # boot-ish
    'boot0':             [0.0] * 6,
    'boot_J4hi':         [0.0, 0.0, 0.0, 1.5708, 0.0, 0.0],
    'boot_J1hi':         [1.5708, 0.0, 0.0, 0.0, 0.0, 0.0],
    'folded_wsing':      [0.0, -1.0, 0.02, 0.0, 0.0, 0.0],
}
solvers = dict(a.split('=') for a in sys.argv[1:]) or {'merged': MERGED, 'base': BASE}
mods = {k: load(p) for k, p in solvers.items()}
res = {}
for pn, q0 in POSES.items():
    q0 = np.clip(np.array(q0, float), kin.lower, kin.upper)
    for cn in tf.CMD_NAMES:
        v, w = tf.command_world(kin, q0, cn)
        row = {}
        for sn, mod in mods.items():
            Q, C = gates.episode(mod, kin, q0, [(1.5, v, w), (0.5, np.zeros(3), np.zeros(3))], {})
            m = met(Q, C)
            row[sn] = dict(p=round(m['progress'], 3), off=round(m['off'], 3), whip=round(m['whip'], 1),
                           qdd=round(qdd_peak(Q), 1), viol=viol(Q),
                           drift=round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[150])[:3, 3])), 4))
        res[f'{pn}|{cn}'] = row
        flag = ''
        if 'merged' in row and 'base' in row:
            a, b = row['merged'], row['base']
            if a['p'] < b['p'] - 0.15:
                flag += ' REGRESS'
            if a['p'] < 0.15 and b['p'] >= 0.15:
                flag += ' NEWSTUCK'
            if a['whip'] > 50 or a['viol'] or a['qdd'] > 30:
                flag += ' WILD'
        print(f'{pn:20s} {cn:8s}', ' '.join(f'{k}:{r["p"]:.3f}/{r["off"]:.2f}/w{r["whip"]}/a{r["qdd"]}' for k, r in row.items()),
              flag, flush=True)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
