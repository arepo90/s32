"""Long random joystick sessions through the node emulation, merged vs base.

  python3 sessions.py <merged|base> <q0: boot|ready> <scale> <seed0> <nseeds> [dur]
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

which, q0n, scale, s0, nseeds = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
dur = float(sys.argv[6]) if len(sys.argv) > 6 else 60.0
kin = ns.ArmKin()
mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
q0 = np.zeros(6) if q0n == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
for seed in range(s0, s0 + nseeds):
    segs = ns.random_segs(seed, dur, scale)
    r = ns.drive(mod, kin, q0, segs)
    m = ns.analyse(kin, r)
    m = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    print(json.dumps(dict(which=which, q0=q0n, scale=scale, seed=seed, **m), default=float), flush=True)
