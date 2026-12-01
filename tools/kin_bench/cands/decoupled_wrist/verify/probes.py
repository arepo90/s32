#!/usr/bin/env python3
"""Adversarial probes for cands/decoupled_wrist/solver.py (verifier-written).
Run from the scratchpad root:  python3 cands/decoupled_wrist/verify/probes.py [solver.py]
"""
import json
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
X, Y, Z = np.eye(3)
O = np.zeros(3)
WT = np.diag([1, 1, 1, .25, .25, .25])


def S(*items):
    return [(d, np.asarray(v, float), np.asarray(w, float)) for d, v, w in items]


def wax(q, i):
    z = kin.frames(np.asarray(q, float))[1]
    return Rw @ z[i]


def lost_world(q):
    z = kin.frames(np.asarray(q, float))[1]
    n = np.cross(z[3], z[4])
    return Rw @ (n / np.linalg.norm(n))


def trace(sc, dt=0.01, params=None):
    """Own loop (no stick ramp other than run's) recording per-tick metrics; supports dt != 0.01."""
    params = params or {}
    sol = mod.make_solver(kin, dt, **params)
    q = np.asarray(sc['q0'], float).copy()
    sol.reset(q.copy())
    cmd = np.zeros(6)
    rows = []
    qd_prev = np.zeros(6)
    A_LIN, A_ANG = 1.5, 5.0
    for si, (dur, vw, ww) in enumerate(sc['segs']):
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / dt))):
            d = tgt[:3] - cmd[:3]; n = np.linalg.norm(d); lim = A_LIN * dt
            cmd[:3] = tgt[:3] if n <= lim else cmd[:3] + d * lim / n
            d = tgt[3:] - cmd[3:]; n = np.linalg.norm(d); lim = A_ANG * dt
            cmd[3:] = tgt[3:] if n <= lim else cmd[3:] + d * lim / n
            t0 = time.perf_counter()
            qn = np.asarray(sol.step(q.copy(), cmd.copy()), float)
            el = time.perf_counter() - t0
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt])
            wa, wc = WT @ xa, WT @ cmd
            nc = np.linalg.norm(wc)
            qd = (qn - q) / dt
            rows.append(dict(seg=si, nc=nc, al=float(wa @ wc / nc) if nc > 1e-9 else 0.0,
                             off=float(np.linalg.norm(wa - (wa @ wc) / nc ** 2 * wc)) if nc > 1e-9 else 0.0,
                             sp=float(np.linalg.norm(wa)), qd=qd, qdd=np.max(np.abs(qd - qd_prev)) / dt,
                             q=qn.copy(), ms=el * 1e3,
                             finite=bool(np.all(np.isfinite(qn))),
                             lim=bool(np.any(qn < kin.lower - 1e-6) or np.any(qn > kin.upper + 1e-6))))
            qd_prev = qd
            q = qn
    return rows


def summarize(rows, dt):
    out = {}
    segs = sorted(set(r['seg'] for r in rows))
    for s in segs:
        rr = [r for r in rows if r['seg'] == s]
        c = sum(r['nc'] for r in rr if r['nc'] > 0.01) * dt
        a = sum(r['al'] for r in rr if r['nc'] > 0.01) * dt
        o = sum(r['off'] for r in rr if r['nc'] > 0.01) * dt
        dr = sum(r['sp'] for r in rr if r['nc'] < 1e-9) * dt
        st = np.mean([r['al'] / r['nc'] < 0.1 for r in rr if r['nc'] > 0.01]) if c > 0 else None
        out[s] = dict(prog=round(a / c, 3) if c > 1e-9 else None, off=round(o / c, 3) if c > 1e-9 else None,
                      stuck=round(float(st), 3) if st is not None else None, drift=round(dr, 5))
    allr = rows
    out['all'] = dict(qd_pk=round(max(np.max(np.abs(r['qd'])) for r in allr), 3),
                      qdd_pk=round(max(r['qdd'] for r in allr), 2),
                      jerky=int(sum(r['qdd'] > 30 for r in allr)),
                      nan=int(sum(not r['finite'] for r in allr)), lim=int(sum(r['lim'] for r in allr)),
                      ms_p99=round(float(np.percentile([r['ms'] for r in allr], 99)), 3),
                      q_final=[round(float(v), 3) for v in allr[-1]['q']])
    return out


def worst_window(rows, dt, win=0.5):
    """worst windowed off/cmd and worst windowed (1-progress) while commanded."""
    n = int(win / dt)
    best = (0, None)
    for i in range(0, len(rows) - n):
        rr = rows[i:i + n]
        c = sum(r['nc'] for r in rr if r['nc'] > 0.01)
        if c < 0.5 * n * 0.05:
            continue
        o = sum(r['off'] for r in rr if r['nc'] > 0.01) / c
        if o > best[0]:
            best = (o, i * dt)
    return best


results = {}


def probe(name, sc, dt=0.01, params=None, note=''):
    rows = trace(sc, dt, params)
    s = summarize(rows, dt)
    ww = worst_window(rows, dt)
    s['worst_0.5s_off'] = [round(ww[0], 3), ww[1]]
    s['note'] = note
    results[name] = s
    print(f'== {name}  ({note})')
    for k, v in s.items():
        if k != 'note':
            print('   ', k, v)
    return rows


SH = [0.0, -0.74, 1.34, 0.0, 0.7, 0.0]

# 1. reversal at boundary: long push out then immediate reverse, plus release-then-reverse
probe('boundary_reverse_fast', dict(q0=READY, segs=S((8.0, V * X, O), (0.3, -V * X, O), (0.3, V * X, O),
                                                       (2.0, -V * X, O), (1.0, O, O))),
      note='8s push out, quick in/out/in reversals at full stretch, release')
probe('boundary_diag_reverse', dict(q0=READY, segs=S((6.0, V * (X + Z) / math.sqrt(2), O),
                                                       (2.0, -V * (X + Z) / math.sqrt(2), O), (1.0, O, O))),
      note='diagonal push out/up to boundary then reverse')
# 2. long push into J6 limit, release: any self motion after release?
a6 = wax(READY, 5)
probe('limit_hold_release', dict(q0=READY, segs=S((8.0, O, W * a6), (2.0, O, O), (1.5, O, -W * a6), (1.0, O, O))),
      note='roll into J6 limit 8s, release 2s (drift), roll back')
probe('limit_hold_translate', dict(q0=READY, segs=S((5.0, O, W * a6), (2.0, V * Y, W * a6), (2.0, O, O))),
      note='pinned J6 then add sideways translate while still pushing roll')
# 3. tiny commands
probe('tiny_ready', dict(q0=READY, segs=S((2.0, 0.01 * V * Y, O), (2.0, O, 0.01 * W * X), (0.5, O, O))),
      note='1% stick at READY')
probe('tiny_boot', dict(q0=[0.0] * 6, segs=S((2.0, 0.01 * V * Z, O), (2.0, O, 0.01 * W * Y), (0.5, O, O))),
      note='1% stick at boot pose q=0')
lq = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
probe('tiny_lost_exact', dict(q0=lq, segs=S((3.0, O, 0.02 * W * lost_world(lq)), (0.5, O, O))),
      note='2% stick EXACTLY along lost axis at J5=0, J4=0')
# 4. wiggle across the wrist singularity (fast sign flips of a feasible command)
qx = [0.0, -1.7, 0.969, 0.0, 0.08, 0.0]
a5 = wax(qx, 4)
probe('wiggle_cross', dict(q0=qx, segs=S(*[(0.15, O, (1 if i % 2 else -1) * W * a5) for i in range(20)], (0.5, O, O))),
      note='J5-axis rotation flipping sign every 0.15 s around J5=0')
lw = lost_world(qx)
probe('wiggle_lost', dict(q0=qx, segs=S(*[(0.2, O, (1 if i % 2 else -1) * W * lw) for i in range(16)], (0.5, O, O))),
      note='lost-axis rotation flipping every 0.2 s near J5=0 (J4 thrash?)')
# 5. combined / exact singular starts with commands exactly along lost directions
probe('boot_lost_exact', dict(q0=[0.0] * 6, segs=S((3.0, O, W * lost_world([0.0] * 6)), (0.5, O, O))),
      note='boot pose, command exactly along lost wrist axis')
probe('boot_lost_neg', dict(q0=[0.0] * 6, segs=S((3.0, O, -W * lost_world([0.0] * 6)), (0.5, O, O))),
      note='boot pose, negative lost axis')
qs = [0.0, -2.3, 2.9727, 0.0, 0.0, 0.0]
probe('stretch_wrist_out', dict(q0=qs, segs=S((2.0, V * X, O), (2.0, -V * X, O), (0.5, O, O))),
      note='start exactly stretched + wrist straight, push outward then inward')
probe('stretch_wrist_lost', dict(q0=qs, segs=S((3.0, O, W * lost_world(qs)), (0.5, O, O))),
      note='stretched + wrist exact, rotate about lost axis')
# exact shoulder singularity: find q2 with wc on J1 axis at q3 fixed
from scipy.optimize import brentq  # noqa: E402


def wc_rad(q2, q3=1.34):
    q = np.array([0.0, q2, q3, 0.0, 0.7, 0.0])
    _, z, p = kin.frames(q)
    wc = p[4]
    d = wc - p[0]
    return float(np.cross(d, z[0]) @ np.array([1, 0, 0])) if False else float(np.linalg.norm(np.cross(d, z[0])))


qgrid = np.linspace(-1.2, -0.3, 400)
rr = [wc_rad(g) for g in qgrid]
q2s = float(qgrid[int(np.argmin(rr))])
from scipy.optimize import minimize_scalar  # noqa: E402
q2s = float(minimize_scalar(wc_rad, bounds=(q2s - 0.01, q2s + 0.01), method='bounded', options=dict(xatol=1e-10)).x)
qsh = [0.0, q2s, 1.34, 0.0, 0.7, 0.0]
print('exact shoulder q2', q2s, 'wc radius', wc_rad(q2s))
probe('shoulder_exact_side', dict(q0=qsh, segs=S((1.5, V * Y, O), (1.5, -V * Y, O), (0.5, O, O))),
      note=f'wc exactly on J1 axis (r={wc_rad(q2s):.1e}), sideways cmd')
probe('shoulder_exact_mix', dict(q0=qsh, segs=S((1.5, V * (Y + X) / math.sqrt(2), O), (1.5, O, W * Z), (0.5, O, O))),
      note='exact shoulder, diagonal translate then yaw')
# 6. dt = 0.02
for nm, sc in [('dt02_wrist_cross', dict(q0=[0.0, -1.7, 0.969, 0.0, 0.5, 0.0],
                                         segs=S((2.0, O, -W * wax([0.0, -1.7, 0.969, 0.0, 0.5, 0.0], 4)), (0.5, O, O)))),
               ('dt02_boot', dict(q0=[0.0] * 6, segs=S((1.0, V * Z, O), (1.0, V * X, O), (1.0, O, W * Y),
                                                       (1.0, O, W * Z), (1.0, O, W * X), (0.5, O, O)))),
               ('dt02_stretch', dict(q0=READY, segs=S((4.0, V * X, O), (1.0, V * Z, O), (2.0, -V * X, O), (0.5, O, O)))),
               ('dt02_random', dict(q0=READY, segs=random_segs(4242, 30.0, 1.0)))]:
    probe(nm, sc, dt=0.02, note='dt=0.02')
# 7. determinism: run random twice
r1 = trace(dict(q0=READY, segs=random_segs(555, 15.0, 1.0)))
r2 = trace(dict(q0=READY, segs=random_segs(555, 15.0, 1.0)))
det = max(float(np.max(np.abs(a['q'] - b['q']))) for a, b in zip(r1, r2))
print('determinism max |dq| between identical runs:', det)
results['determinism_max_dq'] = det
# 8. robustness to bad inputs: NaN twist, q slightly outside limits, huge twist
sol = mod.make_solver(kin, 0.01)
sol.reset(np.zeros(6))
out = {}
qn = sol.step(np.zeros(6), np.array([np.nan, 0, 0, 0, 0, 0]))
out['nan_twist'] = [round(float(v), 5) for v in qn]
qn = sol.step(np.zeros(6), np.array([1e6, 0, 0, 0, 1e6, 0]))
out['huge_twist_qd'] = [round(float(v) / 0.01, 3) for v in qn]
sol = mod.make_solver(kin, 0.01)
qb = np.array(READY); qb[5] = kin.upper[5] + 0.05
sol.reset(qb)
qn = sol.step(qb.copy(), np.zeros(6))
out['out_of_limit_q_jump_rad'] = round(float(np.max(np.abs(qn - qb))), 4)
print('bad inputs', out)
results['bad_inputs'] = out
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probes_out.json'), 'w') as f:
    json.dump(results, f, indent=1, default=str)
