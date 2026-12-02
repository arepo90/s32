"""chatter runs on chosen scenarios with param variants.  python3 chat1.py scen1,scen2 '[{}...]'"""
import json, sys
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
import numpy as np
from chatter import SCS, runs, drive_sc, MODS, DT
mod = MODS['merged']
for p in json.loads(sys.argv[2]):
    out = {}
    for sn in sys.argv[1].split(','):
        Q = drive_sc(mod, SCS[sn], p)
        qdd = np.diff(np.diff(Q, axis=0) / DT, axis=0) / DT
        r = runs(qdd)
        out[sn] = (len(r), sum(x[2] for x in r), r[:4], round(float(np.abs(qdd).max()), 1))
    print(json.dumps(p), out, flush=True)
