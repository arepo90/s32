"""Equivalence check: merged solver with other tracks' flags off == each track's solver."""
import sys, os, json
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates
from kin import ArmKin
kin = ArmKin()
OFF = dict(
    hygiene=dict(stop_creep=False, hygiene=False),
    wrist=dict(sw_prop=False, sw_branch=False, sw_couple=False),
    elbow=dict(elbow_urdf=False, elbow_probe=False, elbow_recentre=False, sh_escape=False),
    boot=dict(boot_unfold=False),
)
m = gates.load(os.path.join(ROOT, 'hybrid/merged/solver.py'))
import scenarios
scs = scenarios.build(kin)
names = sys.argv[1:] or ['random_joystick', 'boot_zero', 'shoulder_pass', 'wrist_lost_dir', 'joint_limit_roll']
for t in OFF:
    ref = gates.load(os.path.join(ROOT, f'hybrid/{t}/solver.py'))
    p = {}
    for o, d in OFF.items():
        if o != t:
            p.update(d)
    worst = 0.0
    for n in names:
        sc = scs[n]
        segs = [(s[0], s[1], s[2]) if len(s) == 3 else s for s in sc['segs']]
        Qa, _ = gates.episode(m, kin, sc['q0'], sc['segs'], p)
        Qb, _ = gates.episode(ref, kin, sc['q0'], sc['segs'], {})
        worst = max(worst, float(np.max(np.abs(Qa - Qb))))
    print(t, 'max|dq| =', worst)
