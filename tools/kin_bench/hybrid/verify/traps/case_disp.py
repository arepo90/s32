"""World-frame tool displacement over time for trap ids (merged vs base). usage: case_disp.py ids [secs]"""
import json, os, sys
import numpy as np
from common import load, kin, MERGED, BASE, gates
db = json.load(open(os.path.join(gates.ROOT, 'trap/cases.json')))
CF, CS = db['configs'], {c['id']: c for c in db['cases']}
T = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
for i in [int(x) for x in sys.argv[1].split(',')]:
    c = CS[i]; q0 = np.array(CF[c['cfg']]['q0']); v, w = np.array(c['v_world']), np.array(c['w_world'])
    print(i, c['cmd'], c['cat'], c['label_strict'], 'q0', np.round(q0, 3).tolist(), 'v', v, 'w', w)
    for name, path in (('merged', MERGED), ('base', BASE)):
        Q, C = gates.episode(load(path), kin, q0, [(T, v, w), (0.5, 0 * v, 0 * w)], {})
        p0 = kin.R_world_base @ kin.fk(Q[0])[:3, 3]
        for k in (25, 50, 100, 200, 300, len(Q) - 1):
            if k < len(Q):
                d = kin.R_world_base @ kin.fk(Q[k])[:3, 3] - p0
                print(f'   {name} t={k/100:.2f} dp_world_cm={np.round(d*100,1).tolist()} q={np.round(Q[k],2).tolist()}')
