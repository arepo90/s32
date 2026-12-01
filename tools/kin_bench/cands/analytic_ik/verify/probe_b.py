"""Probe B: wiggle across the wrist singularity, long limit pushes + release, tiny commands, combined singularity,
dt = 0.02, worst per-tick off spike."""
import numpy as np, math
from vtools import *
from scipy.optimize import least_squares
import scenarios
kin = ArmKin(); mod = load()
Rw = kin.R_world_base
O = np.zeros(3); V, W = 0.15, 0.5
def axes(q): return kin.frames(np.asarray(q, float))[1]

def report(nm, T, rel_from=None, dt=0.01):
    S = seg_summary(T, kin, dt)
    print(f'{nm}: limviol={lim_viol(T,kin)} qd_pk={np.abs(T["qd"]).max():.3f} qdd_pk={T["qdd"].max():.1f} nan={T.get("nan",False)}')
    print('   segs: ' + ' | '.join(f'{s["seg"]}:{(s["prog"] if s["prog"] is not None else float("nan")):.3f}/{(s["off"] if s["off"] is not None else float("nan")):.3f}' for s in S))
    if rel_from is not None:
        # motion after the ramp-down has finished (true release): pose change from the first fully zero-cmd tick
        idx = np.where((T['seg'] >= rel_from) & (T['nc'] == 0))[0]
        if len(idx):
            q0 = T['q'][idx[0]]; q1 = T['q'][-1]
            T0, T1 = kin.fk(q0), kin.fk(q1)
            print(f'   post-release (after stick at exactly 0): dpos={np.linalg.norm(T1[:3,3]-T0[:3,3])*1e3:.3f} mm drot={np.degrees(np.linalg.norm(rot_log(T1[:3,:3]@T0[:3,:3].T))):.3f} deg max|dq|={np.abs(q1-q0).max():.4f} rad; ticks with motion={int(np.sum(np.abs(np.diff(T["q"][idx[0]:],axis=0)).max(1)>1e-9))}')
    return S

READY = scenarios.READY
# 1. wiggle across singularity: wrist_cross axis, sign flips every 0.25 s
q = [0.0, -1.7, 0.969, 0.0, 0.1, 0.0]; a5 = Rw @ axes(q)[4]
T = traced(mod, kin, q, [(0.25, O, (1 if i % 2 == 0 else -1) * W * a5) for i in range(12)] + [(1.0, O, O)])
report('wiggle_across_J5=0 (a5 axis, +-0.25s, q5=0.1)', T, rel_from=12)
print('   J5 range visited', T['q'][:,4].min(), T['q'][:,4].max())
# same but J5 centred exactly at 0 with a lost-axis tilted command 3 deg
q = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]; z = axes(q); a4 = Rw @ z[3]; la = np.cross(z[3], z[4]); la = Rw @ (la/np.linalg.norm(la))
ax = np.cos(np.radians(3)) * a4 + np.sin(np.radians(3)) * la
T = traced(mod, kin, q, [(0.3, O, (1 if i % 2 == 0 else -1) * W * ax) for i in range(10)] + [(1.0, O, O)])
report('wiggle a4 roll 3deg-tilted at J5=0', T, rel_from=10)
print('   J4 travel', np.abs(np.diff(T['q'][:,3])).sum(), ' tool rotation achieved per 0.3s ~', None)

# 2. long pushes into limits, then release
a6 = Rw @ axes(READY)[5]
T = traced(mod, kin, READY, [(10.0, O, W * a6), (3.0, O, O)])
report('J6 roll into limit 10 s then release 3 s', T, rel_from=1)
T = traced(mod, kin, READY, [(8.0, V * np.array([1, 0, 0]), O), (3.0, O, O), (2.0, -V * np.array([1, 0, 0]), O)])
report('push outward 8 s, release 3 s, inward 2 s', T, rel_from=1)
T = traced(mod, kin, READY, [(6.0, V * np.array([0, 0, -1]), W * np.array([0.3, 0.5, 0])), (3.0, O, O), (2.0, V * np.array([0, 0, 1]), O)])
report('push down+rotate 6 s (multi-limit), release 3 s, up 2 s', T, rel_from=1)
T = traced(mod, kin, READY, [(5.0, V * np.array([0, 1, 0]), O), (5.0, V * np.array([0, -1, 0]), O), (2.0, O, O)])
report('sideways y 5 s (to J1 limit / shoulder), reverse 5 s, release', T, rel_from=2)

# 3. reversal at boundary with fast flips
T = traced(mod, kin, READY, [(4.0, V * np.array([1, 0, 0]), O)] + [(0.2, (1 if i % 2 else -1) * V * np.array([1, 0, 0]), O) for i in range(10)] + [(1.0, O, O)])
report('push out 4s then +-x flips every 0.2 s at the boundary', T, rel_from=11)

# 4. tiny commands at READY (1% and 0.1% stick), harness threshold would ignore them
for frac in (0.01, 0.001):
    T = traced(mod, kin, READY, [(2.0, frac * V * np.array([0, 1, 0]), O), (2.0, O, frac * W * np.array([0, 0, 1])), (0.5, O, O)])
    report(f'tiny {frac*100:.1f}% stick y then wz at READY', T, rel_from=2)
    T = traced(mod, kin, [0.0, -1.7, 0.969, 0.0, 0.0, 0.0], [(2.0, frac * V * np.array([0, 1, 0]), O), (0.5, O, O)])
    report(f'tiny {frac*100:.1f}% stick y at J5=0', T, rel_from=1)

# 5. combined: wrist centre on J1 axis + J5 = 0
def f(x):
    q = np.array([0.0, x[0], x[1], 0.0, 0.0, 0.0]); wc = kin.wrist_center(q)
    T0 = kin.frames(q); z1 = T0[1][0]; p1 = T0[2][0]
    r = wc - p1; return r - (r @ z1) * z1
sol = least_squares(f, [-0.74, 1.34], bounds=([-math.pi, 0], [0, 3.49]))
qs = [0.0, sol.x[0], sol.x[1], 0.0, 0.0, 0.0]
print('shoulder+wrist singular q =', np.round(qs, 4).tolist(), 'axis dist =', np.linalg.norm(f(sol.x)))
for nm, vw, ww in (('+y', V * np.array([0, 1, 0]), O), ('+x', V * np.array([1, 0, 0]), O), ('wz', O, W * np.array([0, 0, 1])), ('wx', O, W * np.array([1, 0, 0]))):
    T = traced(mod, kin, qs, [(1.5, vw, ww), (0.5, O, O)])
    report(f'shoulder+wrist singular {nm}', T, rel_from=1)

# 6. worst per-tick off spike (m/s-equivalent) over visible + holdout
import importlib.util
spec = importlib.util.spec_from_file_location('ho', os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
ho = importlib.util.module_from_spec(spec); spec.loader.exec_module(ho)
allsc = dict(scenarios.build(kin)); allsc.update({'HO_' + k: v for k, v in ho.build(kin).items()})
worst = []
for n, sc in allsc.items():
    T = traced(mod, kin, sc['q0'], sc['segs'])
    m = T['nc'] > 0.01
    rel = T['off'][m] / T['nc'][m]
    k = int(np.argmax(T['off']))
    worst.append((n, float(T['off'].max()), float(rel.max()) if m.any() else 0, float(np.percentile(T['ms'], 99)), float(T['ms'].max())))
for w in sorted(worst, key=lambda x: -x[1]):
    print(f'off-spike {w[0]:26s} peak off speed={w[1]:.3f} (weighted m/s) peak off/cmd ratio={w[2]:.2f}  ms p99={w[3]:.2f} max={w[4]:.2f}')
