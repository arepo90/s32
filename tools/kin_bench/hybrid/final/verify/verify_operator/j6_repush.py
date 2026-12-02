"""Creep budget resets on every release: re-press the stick into the J6 stop N times (gate j6_hold pose/command).
python3 j6_repush.py   -> tool translation after the stop is first hit, merged vs base, 1 long push vs 1 s re-presses"""
import sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
kin = ns.ArmKin()
READY = np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
a6 = kin.R_world_base @ kin.frames(READY)[1][5]
O = np.zeros(3)
P = __import__("json").loads(sys.argv[1]) if len(sys.argv) > 1 else {}
for which, path in (("merged", ns.MERGED),) if P else (("merged", ns.MERGED), ("base", ns.BASE)):
    mod = ns.load(path, which)
    for label, segs in (('hold 10 s', [(10.0, O, ns.WR * a6)]),
                        ('4 s + 6 x (1 s push, 0.7 s release)', [(4.0, O, ns.WR * a6)] + [(0.7, O, O), (1.0, O, ns.WR * a6)] * 6),
                        ('4 s + 12 x (0.5 s push, 0.7 s release)', [(4.0, O, ns.WR * a6)] + [(0.7, O, O), (0.5, O, ns.WR * a6)] * 12)):
        Q = ns.drive(mod, kin, READY, segs, P)["Q"]
        hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
        creep = float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3])) if hit is not None else 0.0
        print(f'{which:6s} {label:42s} creep after J6 stop = {creep*1000:.1f} mm')
