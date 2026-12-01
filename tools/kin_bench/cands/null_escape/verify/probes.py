#!/usr/bin/env python3
"""Verifier's adversarial probes for null_escape. Run from scratchpad root:
    python3 cands/null_escape/verify/probes.py cands/null_escape/solver.py
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run  # noqa: E402
from kin import ArmKin, rot_log  # noqa: E402
from scenarios import V, W, READY, _segs  # noqa: E402

X, Y, Z = np.eye(3)
O = np.zeros(3)
STRETCH = 2.9727
kin = ArmKin()
Rw = kin.R_world_base
WT = np.array([1, 1, 1, .25, .25, .25])
mod = run.load_solver(sys.argv[1])
only = sys.argv[2].split(',') if len(sys.argv) > 2 else None


def axes(q):
    return kin.frames(np.asarray(q, float))[1]


def wax(v):
    v = Rw @ v
    return v / np.linalg.norm(v)


def lost_axis(q):
    z = axes(q)
    a = np.cross(z[3], z[4])
    return wax(a / np.linalg.norm(a))


def summ(r):
    keys = ['progress', 'off', 'stuck', 'drift', 'qd_pk', 'vel_viol', 'qdd_pk', 'jerky', 'lim_viol', 'nan', 'smin',
            'ms_p99']
    s = {k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys}
    s['segs'] = ' | '.join(f"{g['i']}:{g['progress']:.2f}/{g['off']:.2f}" if g['progress'] is not None else f"{g['i']}:-"
                           for g in r['segments'])
    if 'error' in r:
        s['error'] = r['error']
    return s


def custom_loop(q0, sched, dt=0.01, ramp=False, solver=None):
    """sched: list of (dur, twist_base[6]). No ramp unless ramp=True. Returns metrics incl. per-seg."""
    sv = solver or mod.make_solver(kin, dt)
    q = np.asarray(q0, float).copy()
    sv.reset(q.copy())
    qd_prev = np.zeros(6)
    out = dict(qd_pk=0, qdd_pk=0, jerky=0, lim=0, nan=False, vel=0, drift=0.0, segs=[], ms=[])
    cmd = np.zeros(6)
    for dur, tw in sched:
        s = dict(cmd=0, al=0, off=0, stuck=0, n=0)
        for _ in range(int(round(dur / dt))):
            if ramp:
                d = tw - cmd
                n = np.linalg.norm(d)
                cmd = tw.copy() if n < 1.5 * dt else cmd + d * 1.5 * dt / n
            else:
                cmd = tw.copy()
            t0 = time.perf_counter()
            qn = np.asarray(sv.step(q.copy(), cmd.copy()), float)
            out['ms'].append(time.perf_counter() - t0)
            if not np.all(np.isfinite(qn)):
                out['nan'] = True
                return out
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt]) * WT
            wc = cmd * WT
            nc = np.linalg.norm(wc)
            if nc > 1e-9:
                ch = wc / nc
                a = xa @ ch
                s['cmd'] += nc * dt
                s['al'] += a * dt
                s['off'] += np.linalg.norm(xa - a * ch) * dt
                s['stuck'] += int(a / nc < 0.1)
                s['n'] += 1
            else:
                out['drift'] += np.linalg.norm(xa) * dt
            qd = (qn - q) / dt
            out['qd_pk'] = max(out['qd_pk'], float(np.max(np.abs(qd))))
            out['vel'] += int(np.any(np.abs(qd) > 1.53))
            qdd = float(np.max(np.abs(qd - qd_prev)) / dt)
            out['qdd_pk'] = max(out['qdd_pk'], qdd)
            out['jerky'] += int(qdd > 30)
            out['lim'] += int(np.any(qn < kin.lower - 1e-6) or np.any(qn > kin.upper + 1e-6))
            qd_prev = qd
            q = qn
        out['segs'].append((round(s['al'] / s['cmd'], 3), round(s['off'] / s['cmd'], 3),
                            round(s['stuck'] / s['n'], 2)) if s['cmd'] > 0 else '-')
    out['q_final'] = [round(float(v), 3) for v in q]
    out['ms_p99'] = round(1e3 * float(np.percentile(out['ms'], 99)), 2)
    del out['ms']
    for k in ('qd_pk', 'qdd_pk', 'drift'):
        out[k] = round(out[k], 4)
    return out


def bt(vw, ww):  # world -> base twist
    return np.concatenate([Rw.T @ np.asarray(vw, float), Rw.T @ np.asarray(ww, float)])


res = {}


def add(name, fn):
    if only and name not in only:
        return
    t = time.time()
    r = fn()
    res[name] = r
    print(name, json.dumps(r), f'({time.time() - t:.1f}s)', flush=True)


def scen(q0, segs):
    return summ(run.run_scenario(mod, kin, dict(q0=q0, segs=segs), {}))


# 1. boundary reversals: push out until pinned, then rapid in/out reversals
add('rev_boundary_rapid', lambda: scen(READY, _segs((5.0, V * X, O), *[(0.4, (-1) ** (i + 1) * V * X, O) for i in range(10)],
                                                    (1.5, -V * X, O), (0.5, O, O))))
# 2. pinned at stretch, command along boundary tangent then back
add('stretch_exact_out_then_in', lambda: scen([0.0, -2.3, STRETCH, 0.0, -0.9, 0.0],
                                              _segs((2.0, V * X, O), (1.5, -V * X, O), (0.5, O, O))))
# 3. stick wiggle across the wrist singularity along a FEASIBLE axis (J5 axis), sign flips every 0.25 s
q = [0.0, -1.7, 0.969, 0.0, 0.05, 0.0]
a5 = wax(axes(q)[4])
add('wiggle_feasible_wrist', lambda: scen(q, _segs(*[(0.25, O, (-1) ** i * W * a5) for i in range(12)], (0.5, O, O))))
# 4. wiggle along lost axis at EXACT singularity
q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
la = lost_axis(q)
add('wiggle_lost_exact', lambda: scen(q, _segs(*[(0.3, O, (-1) ** i * W * la) for i in range(10)], (0.5, O, O))))
# 5. long push into J6 limit (roll) for 8 s, release, then small orthogonal command
a6 = wax(axes(READY)[5])
add('long_push_limit_release', lambda: scen(READY, _segs((8.0, O, W * a6), (1.0, O, O), (1.0, V * Z, O), (0.5, O, O))))
# 6. long push into limit, then direction change WITHOUT release (wound-up leash?)
add('long_push_limit_turn', lambda: scen(READY, _segs((8.0, O, W * a6), (1.0, V * Z, W * a6), (1.0, V * Y, O), (0.5, O, O))))
# 7. tiny commands (2% stick) everywhere: nominal, near-wrist, at boot
for nm, q0 in [('ready', READY), ('nearwrist', [0.0, -1.7, 0.969, 0.0, 0.02, 0.0]), ('boot', [0.0] * 6)]:
    add(f'tiny_{nm}', lambda q0=q0: custom_loop(q0, [(1.5, bt(0.02 * V * Y, O)), (1.5, bt(O, 0.02 * W * Z)),
                                                    (1.5, bt(0.02 * V * Z, O)), (0.5, np.zeros(6))]))
# 8. tiny command along lost wrist axis at exact singularity (fine positioning in a lost dir)
q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
add('tiny_lost_exact', lambda: custom_loop(q, [(3.0, bt(O, 0.05 * W * lost_axis(q))), (0.5, np.zeros(6))]))
# 9. combined: boot pose, command exactly along lost wrist axis
q = [0.0] * 6
add('boot_lost_dir', lambda: scen(q, _segs((3.0, O, W * lost_axis(q)), (0.5, O, O))))
# 10. combined: shoulder-exact + wrist straight. Find wrist centre on J1 axis: search q2,q3
def shoulder_exact():
    best = None
    for q2 in np.linspace(-3.1, -0.05, 120):
        for q3 in np.linspace(0.05, 3.4, 120):
            qq = np.array([0, q2, q3, 0, 0, 0.])
            wc = kin.wrist_center(qq)
            z1 = axes(qq)[0]
            p1 = kin.frames(qq)[2][0]
            r = wc - p1
            d = np.linalg.norm(r - (r @ z1) * z1)
            if best is None or d < best[0]:
                best = (d, qq)
    return best


d_sh, q_sh = shoulder_exact()
print('shoulder-exact search residual', d_sh, q_sh.tolist())
add('shoulder_wrist_combo', lambda: scen(q_sh.tolist(), _segs((1.5, V * Y, O), (1.0, O, W * lost_axis(q_sh)),
                                                               (1.5, -V * Y, O), (0.5, O, O))))
# 11. abrupt release (no ramp) mid-escape and at full speed: velocity step on stop
q = [0.0, -1.7, 0.969, 0.0, 0.03, 0.0]
add('abrupt_release_escape', lambda: custom_loop(q, [(0.4, bt(O, W * lost_axis(q))), (0.5, np.zeros(6))]))
add('abrupt_release_shoulder', lambda: custom_loop([0.0, -0.74, 1.34, 0.0, 0.7, 0.0], [(0.6, bt(V * Y, O)), (0.5, np.zeros(6))]))
# 12. abrupt full reversal (no ramp)
add('abrupt_reverse', lambda: custom_loop([0.0, -0.74, 1.34, 0.0, 0.7, 0.0], [(0.6, bt(V * Y, O)), (0.6, bt(-V * Y, O)), (0.3, np.zeros(6))]))
# 13. dt = 0.02 on a few scenarios (ramped)
for nm, q0, sched in [
    ('dt02_wrist_lost', [0.0, -1.7, 0.969, 0.0, 0.03, 0.0], [(3.0, bt(O, W * lost_axis([0, -1.7, .969, 0, .03, 0])))]),
    ('dt02_stretch', READY, [(4.0, bt(V * X, O)), (2.0, bt(-V * X, O))]),
    ('dt02_shoulder', [0.0, -0.74, 1.34, 0.0, 0.7, 0.0], [(1.5, bt(V * Y, O)), (1.5, bt(-V * Y, O))]),
    ('dt02_boot', [0.0] * 6, [(1.0, bt(V * Z, O)), (1.0, bt(V * X, O)), (1.0, bt(O, W * Y))]),
]:
    add(nm, lambda q0=q0, sched=sched: custom_loop(q0, sched + [(0.5, np.zeros(6))], dt=0.02, ramp=True))
# 14. NaN / huge twist / q out of limits input robustness
def robust():
    out = {}
    sv = mod.make_solver(kin, 0.01)
    sv.reset(np.zeros(6))
    q = np.zeros(6)
    for tw in [np.full(6, np.nan), np.full(6, np.inf), np.array([100, 0, 0, 0, 0, 0.]), np.array([0, 0, 0, 0, 0, 1e6]),
               np.array([1e-10, 0, 0, 0, 0, 0])]:
        try:
            qn = sv.step(q, tw)
            out[str(tw[:1].tolist() + tw[5:].tolist())] = dict(finite=bool(np.all(np.isfinite(qn))),
                                                                dqmax=float(np.max(np.abs(qn - q))))
        except Exception as e:  # noqa
            out[str(tw.tolist())] = f'EXC {type(e).__name__}: {e}'
    sv = mod.make_solver(kin, 0.01)
    qo = kin.upper + 0.05
    sv.reset(qo)
    try:
        qn = sv.step(qo, np.array([0.05, 0, 0, 0, 0, 0.]))
        out['q_outside'] = dict(finite=bool(np.all(np.isfinite(qn))), inside=bool(np.all(qn <= kin.upper + 1e-9)),
                                jump=float(np.max(np.abs(qn - qo))))
    except Exception as e:  # noqa
        out['q_outside'] = f'EXC {e}'
    return out


add('robust_inputs', robust)
# 15. determinism: run wrist_lost_dir_exact twice in custom loop, compare final q
def determinism():
    q = [0.0, -1.7, 0.969, 0.8, 0.0, 0.0]
    a = custom_loop(q, [(3.0, bt(O, W * lost_axis(q)))])
    b = custom_loop(q, [(3.0, bt(O, W * lost_axis(q)))])
    return dict(same=a['q_final'] == b['q_final'], qa=a['q_final'])


add('determinism', determinism)
# 16. exactly singular + command EXACTLY along lost dir in base frame computed with solver's own SVD (no world rounding)
def exact_null():
    out = {}
    for q in ([0.0] * 6, [0.0, -1.7, 0.969, 0.0, 0.0, 0.0], [0.0, -2.3, STRETCH, 0.0, 0.0, 0.0], q_sh.tolist()):
        J = kin.jacobian(np.array(q))
        U, S, Vt = np.linalg.svd(WT[:, None] * J)
        u = U[:, -1] / WT  # base twist along least-achievable weighted direction
        tw = u / np.linalg.norm(u * WT) * 0.15
        for sgn in (1, -1):
            r = custom_loop(q, [(2.0, sgn * tw), (0.3, np.zeros(6))], ramp=True)
            out[f'{q[1]:.2f},{q[2]:.3f},s{sgn}'] = dict(seg=r['segs'][0], qd_pk=r['qd_pk'], qdd_pk=r['qdd_pk'],
                                                        nan=r['nan'], lim=r['lim'], smin_start=round(float(S[-1]), 5))
    return out


add('exact_null_dirs', exact_null)
# 17. hold-in-limit then reverse: stays stuck? push J5 lost/limit via pitch for long then reverse
a5r = wax(axes(READY)[4])
add('pitch_limit_reverse', lambda: scen(READY, _segs((6.0, O, W * a5r), (2.0, O, -W * a5r), (0.5, O, O))))
# 18. random stick from exactly stretched + straight wrist
from scenarios import random_segs  # noqa
add('random_from_double_sing', lambda: scen([0.0, -2.3, STRETCH, 0.0, 0.0, 0.0], random_segs(4242, 30.0, 1.0)))
add('random_from_shoulder_exact', lambda: scen(q_sh.tolist(), random_segs(4343, 30.0, 1.0)))
json.dump(res, open(os.path.join(ROOT, 'cands/null_escape/verify', 'probes_' + os.path.basename(sys.argv[1])[:-3] + '.json'), 'w'), indent=1, default=str)
