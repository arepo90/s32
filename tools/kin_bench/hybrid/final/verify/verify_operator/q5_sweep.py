"""How far from the wrist singularity does the small-stick dead zone extend?
Pose = fine pose with q5 swept; command = rotation about the local lost axis (a4 x a5) and about world z;
stick 3/10/30 %, held 1.5 s through the node emulation.  python3 q5_sweep.py"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

kin = ns.ArmKin()
M = ns.load(ns.MERGED, 'merged')
B = ns.load(ns.BASE, 'base')
Rw = kin.R_world_base
O = np.zeros(3)


def ep(mod, q0, w, p):
    r = ns.drive(mod, kin, q0, [(1.5, O, w)], p)
    Q, TW = r['Q'], r['TW']
    cd = al = of = jt = tm = 0.0
    for k in range(150):
        x = ns.WT * ns.tool_delta(kin, Q[k], Q[k + 1])
        jt += float(np.sum(np.abs(Q[k + 1] - Q[k])))
        tm += float(np.linalg.norm(x))
        wc = ns.WT * TW[k] * ns.DT
        nc = np.linalg.norm(wc)
        if nc > 1e-7:
            a = float(x @ wc) / nc
            cd += nc
            al += a
            of += float(np.linalg.norm(x - a * wc / nc))
    return dict(p=round(al / cd, 3), off=round(of / cd, 3), whip=round(jt / max(tm, 1e-9), 1))


for q5 in (0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40):
    q0 = np.array([0.0, -1.7, 0.969, 0.0, q5, 0.0])
    z = kin.frames(q0)[1]
    lost = np.cross(z[3], z[4])
    lost = Rw @ (lost / np.linalg.norm(lost))
    for s in (0.03, 0.10, 0.30):
        w = s * ns.WR * lost
        print(json.dumps(dict(q5=q5, s=s, merged=ep(M, q0, w, {}), base=ep(B, q0, w, {}), m2=ep(M, q0, w, {"sw_pin_band": False, "sw_acc_cap": False}),
                              m_noprop=ep(M, q0, w, {'sw_prop': False}))), flush=True)
