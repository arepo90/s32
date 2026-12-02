"""Hysteresis / chatter at gate and branch boundaries, operator stick that sweeps slowly through a threshold.

  python3 boundaries.py <merged|base> [params-json]
Cases:
  elbow_sweep  READY, push +x full stick 4 s (to the stretched-elbow band), then the stick direction turns
               slowly from +x to +z (outward -> tangential) over 6 s at full/30 % stick: the elbow_cross
               gate (cos > elb_out) is crossed while sitting in/near the band.
  elbow_tang   same push, then pure tangential (+z, -z, +y) 2 s each: does J3 cross q3*?
  wrist_rot    q5 = 0.02: rotation command whose direction turns slowly in the plane normal to a5 (sweeps
               through the lost axis and the J4 branch tie) at 10 % and 50 % stick.
  stick_ramp   q5 = 0.02, lost-axis rotation with stick magnitude rising linearly 0 -> 60 % over 6 s.
  q5_band      lost-axis rotation at q5 just around the swing gate edge (0.12 .. 0.30), 20 % stick 3 s.
  sh_sweep     shoulder pose (wc on J1 axis), lateral stick whose magnitude sweeps 0 -> 100 % -> 0.
Metrics: chatter = number of per-joint qd sign reversals with |qd| > 0.05 rad/s on both sides,
qdd peak, jerky ticks (> 30 rad/s^2), progress, q3 crossing of q3*.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

which = sys.argv[1]
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
kin = ns.ArmKin()
mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
Rw = kin.R_world_base
X, Y, Z = np.eye(3)
O = np.zeros(3)
READY = np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
Q3S = 2.97289


def report(name, r, extra=None):
    Q, TW, MODE = r['Q'], r['TW'], r['MODE']
    qd = np.diff(Q, axis=0) / ns.DT
    qdd = np.diff(qd, axis=0) / ns.DT
    rev = np.zeros(6, int)
    for j in range(6):
        sgn, last = 0, 0.0
        for k in range(len(qd)):
            if abs(qd[k, j]) > 0.05:
                s = 1 if qd[k, j] > 0 else -1
                if sgn and s != sgn:
                    rev[j] += 1
                sgn = s
    cd = al = of = 0.0
    for k, m in enumerate(MODE):
        if m != 'active':
            continue
        x = ns.WT * ns.tool_delta(kin, Q[k], Q[k + 1])
        wc = ns.WT * TW[k] * ns.DT
        nc = np.linalg.norm(wc)
        if nc > 1e-6:
            a = float(x @ wc) / nc
            cd += nc
            al += a
            of += float(np.linalg.norm(x - a * wc / nc))
    out = dict(which=which, case=name, progress=round(al / cd, 3) if cd else None, off=round(of / cd, 3) if cd else None,
               reversals=rev.tolist(), qdd_peak=round(float(np.max(np.abs(qdd))), 1),
               jerky=int(np.sum(np.max(np.abs(qdd), axis=1) > 30)),
               q3_min=round(float(Q[:, 2].min()), 3), q3_max=round(float(Q[:, 2].max()), 3),
               q3_cross=bool(Q[:, 2].min() < Q3S < Q[:, 2].max()), clamps=r['node'].clamps)
    if extra:
        out.update(extra)
    print(json.dumps(out), flush=True)


def sweep_dir(d0, d1, T, mag, lin=True, n=60):
    segs = []
    for i in range(n):
        th = (i + 0.5) / n * (np.pi / 2)
        d = np.cos(th) * d0 + np.sin(th) * d1
        segs.append((T / n, mag * ns.V * d, O) if lin else (T / n, O, mag * ns.WR * d))
    return segs


for mag in (1.0, 0.3):
    segs = [(4.0, ns.V * X, O)] + sweep_dir(X, Z, 6.0, mag) + [(0.6, O, O)]
    report(f'elbow_sweep_{mag}', ns.drive(mod, kin, READY, segs, params))
    segs = [(4.0, ns.V * X, O)] + sweep_dir(X, -Z, 6.0, mag) + [(0.6, O, O)]
    report(f'elbow_sweep_down_{mag}', ns.drive(mod, kin, READY, segs, params))
    for tdir, tn in ((Z, '+z'), (-Z, '-z'), (Y, '+y')):
        segs = [(4.0, ns.V * X, O), (3.0, mag * ns.V * tdir, O), (2.0, -mag * ns.V * X, O), (0.6, O, O)]
        report(f'elbow_tang{tn}_{mag}', ns.drive(mod, kin, READY, segs, params))

qw = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0])
z = kin.frames(qw)[1]
a5 = z[4] / np.linalg.norm(z[4])
lost = np.cross(z[3], z[4])
lost /= np.linalg.norm(lost)
oth = np.cross(a5, lost)
for mag in (0.1, 0.5):
    segs = []
    n = 80
    for i in range(n):
        th = (i + 0.5) / n * np.pi
        segs.append((8.0 / n, O, mag * ns.WR * (Rw @ (np.cos(th) * oth + np.sin(th) * lost))))
    segs.append((0.6, O, O))
    report(f'wrist_rot_{mag}', ns.drive(mod, kin, qw, segs, params))
segs = [(0.1, O, (0.6 * (i + 0.5) / 60) * ns.WR * (Rw @ lost)) for i in range(60)] + [(0.6, O, O)]
report('stick_ramp', ns.drive(mod, kin, qw, segs, params))
for q5 in (0.10, 0.14, 0.18, 0.22, 0.26, 0.30):
    qq = qw.copy()
    qq[4] = q5
    zz = kin.frames(qq)[1]
    lo_ = np.cross(zz[3], zz[4])
    lo_ /= np.linalg.norm(lo_)
    r = ns.drive(mod, kin, qq, [(3.0, O, 0.2 * ns.WR * (Rw @ lo_)), (0.6, O, O)], params)
    report(f'q5_band_{q5}', r, dict(j4_travel=round(float(np.sum(np.abs(np.diff(r['Q'][:, 3])))), 3)))
qs = np.array([0.0, -0.682207, 1.34, 0.0, -0.9, 0.0])
segs = [(0.1, (min(i, 100 - i) / 50.0) * ns.V * Y, O) for i in range(100)] + [(0.6, O, O)]
report('sh_sweep', ns.drive(mod, kin, qs, segs, params))
segs = [(0.1, 0.1 * ns.V * Y * (1 if (i // 5) % 2 == 0 else -1), O) for i in range(40)] + [(0.6, O, O)]
report('sh_wiggle_10pct', ns.drive(mod, kin, qs, segs, params))
