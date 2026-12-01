"""How wide is the 'whirl basin'? READY-like pose with J5 = s, command rotation tilted 5 deg from a4 toward lost axis, and +y translation."""
import numpy as np
from vtools import *
kin = ArmKin(); mod = load()
Rw = kin.R_world_base
for s in (0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.3):
    q0 = [0.0, -1.7, 0.969, 0.0, s, 0.0]
    z = kin.frames(np.array(q0))[1]
    a4 = Rw @ z[3]; la = np.cross(z[3], z[4]); la = Rw @ (la / np.linalg.norm(la))
    out = []
    for vw, ww in ((np.zeros(3), 0.5 * (np.cos(np.radians(5)) * a4 + np.sin(np.radians(5)) * la)), (np.array([0, 0.15, 0]), np.zeros(3))):
        T = traced(mod, kin, q0, [(1.0, vw, ww)])
        S = seg_summary(T, kin)[0]
        out.append((S['prog'], S['off'], np.abs(np.diff(T['q'][:, 3])).sum()))
    print(f'J5={s:5.3f}: rot 5deg-tilt prog/off={out[0][0]:.3f}/{out[0][1]:.3f} J4 travel={out[0][2]:.2f} | +y trans {out[1][0]:.3f}/{out[1][1]:.3f} J4 travel={out[1][2]:.2f}')
