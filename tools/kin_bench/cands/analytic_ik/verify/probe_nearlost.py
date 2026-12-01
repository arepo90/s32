"""At an exactly straight wrist (J5=0) command rotations that are only SLIGHTLY tilted toward the lost axis
(theta = angle between command and the feasible a4 axis), plus plain translations at J5 = 0 / 0.02.
Measures progress/off over 1 s and the J4/J6 travel (null-swing whirl)."""
import numpy as np
from vtools import *
kin = ArmKin(); mod = load()
dls = run.load_solver(os.path.join(ROOT, 'bench', 'solvers', 'dls_baseline.py'))
Rw = kin.R_world_base
def run1(m, q0, vw, ww, dur=1.0):
    T = traced(m, kin, q0, [(dur, vw, ww), (0.5, np.zeros(3), np.zeros(3))])
    S = seg_summary(T, kin)[0]
    trav = np.abs(np.diff(T['q'][:, [3, 5]], axis=0)).sum(0)
    return S['prog'], S['off'], trav, float(np.abs(T['qd']).max())
for q0 in ([0.0, -1.7, 0.969, 0.0, 0.0, 0.0], [0.0, -1.7, 0.969, 0.8, 0.0, -0.4]):
    z = kin.frames(np.array(q0))[1]
    a4 = Rw @ z[3]; la = np.cross(z[3], z[4]); la = Rw @ (la / np.linalg.norm(la))
    print('q0 =', q0)
    for th in (0, 1, 2, 5, 10, 20, 45, 90):
        t = np.radians(th)
        ax = np.cos(t) * a4 + np.sin(t) * la
        r = [run1(m, q0, np.zeros(3), 0.5 * ax) for m in (mod, dls)]
        print(f'  rot tilt {th:3d} deg toward lost: analytic prog/off={r[0][0]:.3f}/{r[0][1]:.3f} J4,J6 travel={np.round(r[0][2],2).tolist()} | dls {r[1][0]:.3f}/{r[1][1]:.3f} travel={np.round(r[1][2],2).tolist()}')
for q0 in ([0.0, -1.7, 0.969, 0.0, 0.0, 0.0], [0.0, -1.7, 0.969, 0.0, 0.02, 0.0], [0.4, -1.2, 1.5, 0.0, 0.0, 0.0]):
    print('q0 =', q0)
    for k, nm in enumerate('xyz'):
        for sg in (1, -1):
            e = np.zeros(3); e[k] = sg * 0.15
            r = [run1(m, q0, e, np.zeros(3)) for m in (mod, dls)]
            print(f'  trans {"+" if sg>0 else "-"}{nm}: analytic {r[0][0]:.3f}/{r[0][1]:.3f} J4,J6 travel={np.round(r[0][2],2).tolist()} qd_pk={r[0][3]:.2f} | dls {r[1][0]:.3f}/{r[1][1]:.3f}')
