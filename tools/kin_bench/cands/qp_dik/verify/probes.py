#!/usr/bin/env python3
"""Adversarial probes for qp_dik (verifier-written). Run from the scratchpad root:
    python3 cands/qp_dik/verify/probes.py [solver.py]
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

SOLVER = sys.argv[1] if len(sys.argv) > 1 else 'cands/qp_dik/solver.py'
kin = ArmKin()
mod = run.load_solver(SOLVER)
Rw = kin.R_world_base
X, Y, Z = np.eye(3)
O = np.zeros(3)
STRETCH = 2.9727


def wa(v):
    v = Rw @ v
    return v / np.linalg.norm(v)


def axes(q):
    return kin.frames(np.asarray(q, float))[1]


def lost_world(q):
    z = axes(q)
    n = np.cross(z[3], z[4])
    return wa(n / np.linalg.norm(n))


def rs(name, sc, params=None, keys=('progress', 'off', 'stuck', 'drift', 'qd_pk', 'vel_viol', 'qdd_pk',
                                     'jerky', 'lim_viol', 'nan', 'smin', 'ms_p99')):
    r = run.run_scenario(mod, kin, sc, params or {})
    row = {k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys}
    def f3(x):
        return '-' if x is None else '%.3f' % x
    row['segs'] = ' | '.join('%d:%s/%s' % (sg['i'], f3(sg['progress']), f3(sg['off'])) for sg in r['segments'])
    row['q_final'] = r['q_final']
    if 'error' in r:
        row['error'] = r['error']
    print(f'{name:28s}', json.dumps(row))
    return r


out = {}

# 1. reversal at the boundary, repeated
segs = []
for i in range(3):
    segs += [(4.0, V * X, O), (0.6, -V * X, O)]
segs += [(2.0, -V * X, O), (0.5, O, O)]
out['rev_boundary_x3'] = rs('rev_boundary_x3', dict(q0=READY, segs=_segs(*segs)))

# 1b. push out + up diagonal at boundary then inward
out['boundary_diag'] = rs('boundary_diag', dict(q0=READY, segs=_segs((5.0, V * (X + Z) / np.sqrt(2), O),
                                                                       (2.0, -V * X, O), (0.5, O, O))))

# 2. fast wiggle across the wrist singularity along the FEASIBLE a5 axis (flip every 0.1 s)
q = [0.0, -1.7, 0.969, 0.0, 0.05, 0.0]
a5 = wa(axes(q)[4])
out['wiggle_a5_fast'] = rs('wiggle_a5_fast', dict(q0=q, segs=_segs(*[(0.1, O, (1 if i % 2 else -1) * W * a5)
                                                                    for i in range(30)], (1.0, O, O))))
# 2b. wiggle exactly at J5=0 along the lost axis, fast flips (0.15 s)
q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
lw = lost_world(q)
out['wiggle_lost_exact'] = rs('wiggle_lost_exact', dict(q0=q, segs=_segs(*[(0.15, O, (1 if i % 2 else -1) * W * lw)
                                                                          for i in range(20)], (1.0, O, O))))

# 3. long hold into J6 limit, then release for 3 s: should not move afterwards
a6 = wa(axes(READY)[5])
r = rs('hold_J6_limit_release', dict(q0=READY, segs=_segs((8.0, O, W * a6), (3.0, O, O))))
out['hold_J6_limit_release'] = r
# 3b. long hold pushing past reach + into J5 limit, release
out['hold_reach_release'] = rs('hold_reach_release', dict(q0=READY, segs=_segs((10.0, V * X, W * a6), (3.0, O, O))))
# 3c. push into J1 limit with big yaw then release
out['hold_J1_release'] = rs('hold_J1_release', dict(q0=READY, segs=_segs((8.0, V * Y, O), (3.0, O, O))))

# 4. tiny commands
for f in (0.01, 1e-3):
    out[f'tiny_{f}'] = rs(f'tiny_{f}', dict(q0=READY, segs=_segs((2.0, f * V * Y, O), (2.0, O, f * W * Z), (0.5, O, O))))
out['tiny_0.01_at_wrist0'] = rs('tiny_0.01_at_wrist0', dict(q0=[0.0, -1.7, 0.969, 0.0, 0.0, 0.0],
                                                            segs=_segs((2.0, O, 0.01 * W * lost_world([0, -1.7, .969, 0, 0, 0])),
                                                                       (2.0, 0.01 * V * Y, O), (0.5, O, O))))

# 5. combined singularities
#    boot pose, command along the lost wrist axis directly
lb = lost_world([0.0] * 6)
out['boot_lost'] = rs('boot_lost', dict(q0=[0.0] * 6, segs=_segs((3.0, O, W * lb), (0.5, O, O))))
#    boot pose, command along each world axis rotation
out['boot_rot_xyz'] = rs('boot_rot_xyz', dict(q0=[0.0] * 6, segs=_segs((1.0, O, W * X), (1.0, O, -W * X), (1.0, O, W * Y),
                                                                      (1.0, O, W * Z), (0.5, O, O))))
#    boot pose, translate down/out/sideways
out['boot_trans'] = rs('boot_trans', dict(q0=[0.0] * 6, segs=_segs((1.0, -V * Z, O), (1.0, V * Y, O), (1.0, -V * X, O),
                                                                   (0.5, O, O))))
#    wrist exactly singular AND J4,J6 both at +limit (no counter-rotation room), lost axis
q = [0.0, -1.7, 0.969, 1.5708, 0.0, 1.5708]
out['lost_no_room'] = rs('lost_no_room', dict(q0=q, segs=_segs((2.0, O, W * lost_world(q)), (1.0, O, O))))
#    shoulder singular + wrist singular, sideways command
q = [0.0, -0.74, 1.34, 0.0, 0.0, 0.0]
out['shoulder_wrist'] = rs('shoulder_wrist', dict(q0=q, segs=_segs((1.5, V * Y, O), (1.5, O, W * lost_world(q)),
                                                                   (1.0, -V * Y, W * Z), (0.5, O, O))))
#    stretched elbow exactly + wrist straight + lost dir
q = [0.0, -2.3, STRETCH, 0.0, 0.0, 0.0]
out['stretch_lost'] = rs('stretch_lost', dict(q0=q, segs=_segs((2.0, V * X, W * lost_world(q)), (1.5, -V * X, O),
                                                                (0.5, O, O))))
#    start EXACTLY at all joint limits (upper)
out['start_upper_lims'] = rs('start_upper_lims', dict(q0=list(kin.upper), segs=_segs((1.0, V * X, O), (1.0, O, W * Z),
                                                                                    (1.0, -V * Z, O), (0.5, O, O))))
#    far elbow branch start
q = [0.3, -1.0, 3.2, 0.2, 0.6, -0.3]
out['far_elbow'] = rs('far_elbow', dict(q0=q, segs=_segs((1.5, V * X, O), (1.5, -V * X, O), (1.0, V * Z, O),
                                                         (0.5, O, O))))

# 6. stick at 5x speed and step (rate limiter can't save it beyond its ramp)
out['stick_5x'] = rs('stick_5x', dict(q0=READY, segs=_segs((1.0, 5 * V * Y, O), (1.0, O, 5 * W * Z), (1.0, -5 * V * Y, 5 * W * X),
                                                          (0.5, O, O))))
# 7. rapid tap/release at 10 Hz
segs = []
for i in range(20):
    segs += [(0.05, V * X, O), (0.05, O, O)]
out['tap_10hz'] = rs('tap_10hz', dict(q0=READY, segs=_segs(*segs, (0.5, O, O))))

# 8. determinism
r1 = run.run_scenario(mod, kin, dict(q0=[0.0] * 6, segs=__import__('scenarios').random_segs(4242, 10.0, 1.5)), {})
r2 = run.run_scenario(mod, kin, dict(q0=[0.0] * 6, segs=__import__('scenarios').random_segs(4242, 10.0, 1.5)), {})
print('determinism q_final equal:', r1['q_final'] == r2['q_final'], r1['q_final'])

# 9. dt = 0.02 (monkey-patch harness DT: ramp, metrics and make_solver all use it)
run.DT = 0.02
print('--- dt = 0.02 ---')
from scenarios import build  # noqa: E402
scs = build(kin)
for n in ('nominal_translate', 'wrist_cross', 'wrist_lost_dir_exact', 'boot_zero', 'elbow_stretch', 'shoulder_pass',
          'joint_limit_roll', 'random_joystick_fast'):
    out['dt02_' + n] = rs('dt02_' + n, scs[n])
run.DT = 0.01

# 10. NaN / inf in the twist (bad joystick driver)
s = mod.make_solver(kin, 0.01)
s.reset(np.array(READY))
qq = np.array(READY, float)
try:
    qn = s.step(qq, np.array([np.nan, 0, 0, 0, 0, 0]))
    print('nan twist ->', qn, 'finite:', np.all(np.isfinite(qn)))
    qn2 = s.step(qn if np.all(np.isfinite(qn)) else qq, np.array([0.1, 0, 0, 0, 0, 0]))
    print('next step after nan twist ->', qn2)
except Exception as e:  # noqa: BLE001
    print('nan twist raised', type(e).__name__, e)

# 11. exact-singular direct calls: q exactly singular, command exactly along the lost direction
s = mod.make_solver(kin, 0.01)
for q in ([0.0] * 6, [0, -1.7, 0.969, 0, 0, 0], [0, -2.3, STRETCH, 0, 0, 0], [0, -0.74, 1.34, 0, 0, 0],
          list(kin.lower), list(kin.upper)):
    q = np.array(q, float)
    s.reset(q)
    z = kin.frames(q)[1]
    n = np.cross(z[3], z[4])
    tw = np.concatenate([O, 0.5 * n / np.linalg.norm(n)])
    qs = q.copy()
    worst = 0.0
    for _ in range(300):
        qn = s.step(qs, tw)
        assert np.all(np.isfinite(qn))
        worst = max(worst, float(np.max(np.abs(qn - qs))) / 0.01)
        qs = qn
    T0, T1 = kin.fk(q), kin.fk(qs)
    print('exact', np.round(q, 3), 'qd_max', round(worst, 3), 'rot achieved',
          np.round(rot_log(T1[:3, :3] @ T0[:3, :3].T), 3), 'cmd 1.5 rad about', np.round(n, 3),
          'dp', round(float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])), 4))

# 12. timing at a cold, loaded machine
s = mod.make_solver(kin, 0.01)
s.reset(np.zeros(6))
qq = np.zeros(6)
rng = np.random.default_rng(0)
ts = []
tw = np.zeros(6)
for i in range(3000):
    if i % 100 == 0:
        tw = np.concatenate([rng.uniform(-.15, .15, 3), rng.uniform(-.5, .5, 3)])
    t0 = time.perf_counter()
    qq = s.step(qq, tw)
    ts.append(time.perf_counter() - t0)
ts = np.array(ts) * 1e3
print('timing ms: med %.3f p99 %.3f max %.3f' % (np.median(ts), np.percentile(ts, 99), ts.max()))

with open(os.path.join(ROOT, 'cands/qp_dik/verify/probes_' + os.path.splitext(os.path.basename(SOLVER))[0] + '.json'), 'w') as f:
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'segments'} | {'segments': v['segments']}
               for k, v in out.items()}, f, indent=1, default=float)
