"""Which feature causes a session-level regression?  python3 ablate.py <q0 boot|ready> <seeds comma> [dur]
Runs the merged solver through the node emulation with one feature group switched off at a time."""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

q0n, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
kin = ns.ArmKin()
mod = ns.load(ns.MERGED, 'merged')
q0 = np.zeros(6) if q0n == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
PROF = {
    'default': {},
    'no_stop': {'stop_creep': False},
    'no_budget': {'creep_budget': False},
    'no_boot': {'boot_unfold': False},
    'no_shoulder': {'sh_escape': False},
    'no_elbowx': {'elbow_cross': False},
    'no_elbow6': {'elbow_probe': False, 'elbow_recentre': False},
    'no_wrist': {'sw_prop': False, 'sw_branch': False, 'sw_couple': False},
    'no_hyg': {'hygiene': False},
}
for seed in seeds:
    segs = ns.random_segs(seed, dur, 1.0)
    for name, p in PROF.items():
        m = ns.analyse(kin, ns.drive(mod, kin, q0, segs, p))
        print(json.dumps(dict(seed=seed, prof=name, progress=round(m['progress'], 3), stuck=round(m['stuck'], 3),
                              freeze_max_s=m['freeze_max_s'], freezes_gt1s=m['freezes_gt1s'],
                              off=round(m['off'], 3))), flush=True)
