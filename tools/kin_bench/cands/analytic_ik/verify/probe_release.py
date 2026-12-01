"""Corrected release check: motion strictly inside the release segment, after the stick ramp reached exactly 0."""
import numpy as np
from vtools import *
import scenarios
kin = ArmKin(); mod = load(); Rw = kin.R_world_base
O = np.zeros(3); V, W = 0.15, 0.5
READY = scenarios.READY
a6 = Rw @ kin.frames(np.array(READY))[1][5]
cases = {
 'J6 roll into limit 10 s': [(10.0, O, W * a6), (3.0, O, O)],
 'push outward 8 s': [(8.0, V * np.array([1, 0, 0]), O), (3.0, O, O), (2.0, -V * np.array([1, 0, 0]), O)],
 'push down+rotate 6 s': [(6.0, V * np.array([0, 0, -1]), W * np.array([0.3, 0.5, 0])), (3.0, O, O), (2.0, V * np.array([0, 0, 1]), O)],
 'y 5 s into J1 region': [(5.0, V * np.array([0, 1, 0]), O), (3.0, O, O)],
 'lost-axis swing interrupted (wrist_lost_dir 0.6 s)': None,
}
z = kin.frames(np.array([0.0, -1.7, 0.969, 0.0, 0.03, 0.0]))[1]
la = np.cross(z[3], z[4]); la = Rw @ (la / np.linalg.norm(la))
cases['lost-axis swing interrupted (wrist_lost_dir 0.6 s)'] = [(0.6, O, W * la), (2.0, O, O)]
q0s = {k: READY for k in cases}; q0s['lost-axis swing interrupted (wrist_lost_dir 0.6 s)'] = [0.0, -1.7, 0.969, 0.0, 0.03, 0.0]
for nm, segs in cases.items():
    T = traced(mod, kin, q0s[nm], segs)
    m = np.where((T['seg'] == 1) & (T['nc'] == 0))[0]
    i0, i1 = m[0], m[-1] + 1
    qa, qb = T['q'][i0], T['q'][i1]
    Ta, Tb = kin.fk(qa), kin.fk(qb)
    mv = np.abs(np.diff(T['q'][i0:i1 + 1], axis=0)).max(1)
    print(f'{nm:50s} after stick=0: dpos={np.linalg.norm(Tb[:3,3]-Ta[:3,3])*1e3:.3f} mm drot={np.degrees(np.linalg.norm(rot_log(Tb[:3,:3]@Ta[:3,:3].T))):.3f} deg max|dq|={np.abs(qb-qa).max():.4f} rad, moving ticks={int((mv>1e-9).sum())}, last moving tick={int(np.max(np.nonzero(mv>1e-9)[0])) if (mv>1e-9).any() else -1}')
