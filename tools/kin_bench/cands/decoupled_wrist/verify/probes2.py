#!/usr/bin/env python3
"""Follow-up probes (verifier): keep-out-band freeze, exact-shoulder freeze, boot lost-axis translation,
tiny commands with low threshold, timing distribution."""
import math
import os
import sys
import time

import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run  # noqa: E402
from kin import ArmKin, rot_log  # noqa: E402
from scenarios import V, W, READY, random_segs  # noqa: E402

SOLVER = sys.argv[1] if len(sys.argv) > 1 else 'cands/decoupled_wrist/solver.py'
kin = ArmKin()
mod = run.load_solver(SOLVER)
Rw = kin.R_world_base
WT = np.diag([1, 1, 1, .25, .25, .25])


def drive(q0, twist_base, secs, dt=0.01):
    """constant base-frame twist (no ramp) -> returns q traj, EE pos traj, R traj."""
    s = mod.make_solver(kin, dt)
    q = np.array(q0, float)
    s.reset(q.copy())
    Q, P, R, T = [q.copy()], [kin.fk(q)[:3, 3]], [kin.fk(q)[:3, :3]], []
    for _ in range(int(secs / dt)):
        t0 = time.perf_counter()
        q = np.asarray(s.step(q.copy(), np.asarray(twist_base, float)), float)
        T.append(time.perf_counter() - t0)
        Tf = kin.fk(q)
        Q.append(q.copy()); P.append(Tf[:3, 3]); R.append(Tf[:3, :3])
    return np.array(Q), np.array(P), R, np.array(T)


def dir_quality(P, R, twist, dt=0.01):
    """total along / off in weighted metric for constant twist."""
    c = WT @ twist
    nc = np.linalg.norm(c)
    ch = c / nc
    al = of = 0.0
    for i in range(len(P) - 1):
        xa = np.concatenate([(P[i + 1] - P[i]), rot_log(R[i + 1] @ R[i].T)])
        wa = WT @ xa
        a = wa @ ch
        al += a
        of += np.linalg.norm(wa - a * ch)
    cmd = nc * dt * (len(P) - 1)
    return al / cmd, of / cmd


# ---- 1. keep-out band: inward commands from inside the elbow band
print('== elbow keep-out band: 5 s inward (radial wc direction) from various q3')
for q3 in [2.80, 2.85, 2.86, 2.90, 2.95, 2.9727, 2.99, 3.05]:
    q0 = [0.0, -2.0, q3, 0.0, -0.9, 0.0]
    T, z, p = kin.frames(np.array(q0))
    wc, j2 = p[4], p[1]
    rad = (wc - j2) / np.linalg.norm(wc - j2)
    tw = np.concatenate([-V * rad, np.zeros(3)])  # inward along wc radial (EE translation)
    Q, P, R, _ = drive(q0, tw, 5.0)
    pr, of = dir_quality(P, R, tw)
    first_move = next((i for i in range(1, len(Q)) if np.max(np.abs(Q[i] - Q[0])) > 1e-4), None)
    print(f'  q3={q3:.4f}: progress {pr:.3f} off {of:.3f}  first joint motion at tick {first_move}  q3_final {Q[-1][2]:.3f}')
    # outward then reversed
for q3 in [2.9727]:
    q0 = [0.0, -2.3, q3, 0.0, 0.0, 0.0]
    for lab, tw in [('-X world', np.concatenate([Rw.T @ (-V * np.eye(3)[0]), np.zeros(3)])),
                    ('+Z world', np.concatenate([Rw.T @ (V * np.eye(3)[2]), np.zeros(3)])),
                    ('yaw world', np.concatenate([np.zeros(3), Rw.T @ (W * np.eye(3)[2])]))]:
        Q, P, R, _ = drive(q0, tw, 5.0)
        pr, of = dir_quality(P, R, tw)
        print(f'  holdout-combo q0, {lab} 5s: progress {pr:.3f} off {of:.3f} dq_total {np.abs(Q[-1]-Q[0]).max():.3f}')

# ---- 2. exact shoulder neighbourhood
from scipy.optimize import minimize_scalar  # noqa: E402


def wc_rad(q2, q3=1.34):
    q = np.array([0.0, q2, q3, 0.0, 0.7, 0.0])
    _, z, p = kin.frames(q)
    return float(np.linalg.norm(np.cross(p[4] - p[0], z[0])))


q2s = float(minimize_scalar(wc_rad, bounds=(-0.75, -0.6), method='bounded', options=dict(xatol=1e-12)).x)
print('== shoulder: sideways (+y world) 3 s at distance r from J1 axis')
for dq2 in [0.0, 1e-4, 3e-4, 1e-3, 1e-2, 0.05]:
    q0 = [0.0, q2s + dq2, 1.34, 0.0, 0.7, 0.0]
    r = wc_rad(q0[1])
    T, z, p = kin.frames(np.array(q0))
    tw = np.concatenate([Rw.T @ (V * np.eye(3)[1]), np.zeros(3)])
    Q, P, R, _ = drive(q0, tw, 3.0)
    pr, of = dir_quality(P, R, tw)
    print(f'  r={r*1000:8.3f} mm: progress {pr:.3f} off {of:.3f}  |dq1| {abs(Q[-1][0]-Q[0][0]):.3f} rad')

# ---- 3. boot pose, rotate about lost wrist axis: how far does the EE translate?
q0 = np.zeros(6)
z = kin.frames(q0)[1]
n = np.cross(z[3], z[4]); n /= np.linalg.norm(n)
print('== boot pose q=0, pure rotation about lost axis n (base) =', np.round(n, 3), ' z1 =', np.round(z[0], 3))
for lab, ww in [('+n', W * n), ('-n', -W * n), ('a4 x? (axis a6)', W * z[5]), ('world yaw', Rw.T @ (W * np.eye(3)[2]))]:
    tw = np.concatenate([np.zeros(3), ww])
    Q, P, R, _ = drive(q0, tw, 3.0)
    pr, of = dir_quality(P, R, tw)
    trans = np.linalg.norm(P[-1] - P[0])
    path = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))
    print(f'  {lab:16s}: progress {pr:.3f} off {of:.3f}  EE translated {trans*1000:.1f} mm (path {path*1000:.1f} mm) '
          f'rot {np.linalg.norm(rot_log(R[-1] @ R[0].T)):.3f} rad  q_final {np.round(Q[-1], 3)}')

# ---- 4. tiny commands (direction quality, no threshold)
print('== tiny commands (2 s constant)')
for lab, q0, tw in [('READY 1% +y', READY, np.concatenate([Rw.T @ (0.01 * V * np.eye(3)[1]), np.zeros(3)])),
                    ('READY 1% rot x', READY, np.concatenate([np.zeros(3), Rw.T @ (0.01 * W * np.eye(3)[0])])),
                    ('q=0 1% +z', np.zeros(6), np.concatenate([Rw.T @ (0.01 * V * np.eye(3)[2]), np.zeros(3)])),
                    ('q=0 0.1% +z', np.zeros(6), np.concatenate([Rw.T @ (0.001 * V * np.eye(3)[2]), np.zeros(3)])),
                    ('J5=0 2% lost', [0, -1.7, 0.969, 0, 0, 0], None)]:
    if tw is None:
        z = kin.frames(np.array(q0, float))[1]
        nn = np.cross(z[3], z[4]); nn /= np.linalg.norm(nn)
        tw = np.concatenate([np.zeros(3), 0.02 * W * nn])
    Q, P, R, _ = drive(q0, tw, 2.0)
    pr, of = dir_quality(P, R, tw)
    print(f'  {lab:16s}: progress {pr:.3f} off {of:.3f}')

# ---- 5. timing distribution on a long random run (own loop)
Q, P, R, T = drive(READY, np.zeros(6), 0.1)
s = mod.make_solver(kin, 0.01)
q = np.array(READY, float)
s.reset(q)
ts = []
cmd = np.zeros(6)
rng = np.random.default_rng(3)
for seg in random_segs(31, 60.0, 1.0):
    tgt = np.concatenate([Rw.T @ seg[1], Rw.T @ seg[2]])
    for _ in range(int(seg[0] / 0.01)):
        cmd = cmd + np.clip(tgt - cmd, -0.05, 0.05)
        t0 = time.perf_counter()
        q = s.step(q.copy(), cmd.copy())
        ts.append(time.perf_counter() - t0)
ts = np.array(ts) * 1e3
print(f'== timing over {len(ts)} ticks: median {np.median(ts):.3f} ms  p99 {np.percentile(ts, 99):.3f} ms  max {ts.max():.3f} ms')
