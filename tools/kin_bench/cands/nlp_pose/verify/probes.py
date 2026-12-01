"""Verifier adversarial probes for nlp_pose. Run from scratchpad root:
    python3 cands/nlp_pose/verify/probes.py [solver.py]
"""
import sys, os, json, time
import numpy as np
ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run
from kin import ArmKin, rot_log, rot_exp
from scenarios import V, W, READY, SHOULDER, _segs

SOLVER = sys.argv[1] if len(sys.argv) > 1 else 'cands/nlp_pose/solver.py'
mod = run.load_solver(SOLVER)
kin = ArmKin()
Rw = kin.R_world_base
X, Y, Z = np.eye(3); O = np.zeros(3)
WT = np.diag([1, 1, 1, .25, .25, .25])


def wa(v):
    v = Rw @ v
    return v / np.linalg.norm(v)


def lost_axis(q):
    z = kin.frames(np.asarray(q, float))[1]
    l = np.cross(z[3], z[4])
    return wa(l / np.linalg.norm(l))


def trace(q0, segs, dt=0.01, params=None):
    """Own loop that keeps per-tick data. segs in WORLD frame like scenarios; returns dict."""
    run.DT = dt
    s = mod.make_solver(kin, dt, **(params or {}))
    q = np.asarray(q0, float).copy(); s.reset(q.copy())
    cmd = np.zeros(6)
    rows = []
    for si, (dur, vw, ww) in enumerate(segs):
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / dt))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
            t0 = time.perf_counter()
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
            el = time.perf_counter() - t0
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt])
            rows.append(dict(seg=si, q=qn.copy(), qd=(qn - q) / dt, cmd=cmd.copy(), xa=xa, ms=el * 1e3,
                             fin=bool(np.all(np.isfinite(qn)))))
            q = qn
    run.DT = 0.01
    return rows


def summarize(rows, dt=0.01):
    qd = np.array([r['qd'] for r in rows]); qdd = np.diff(np.vstack([np.zeros(6), qd]), axis=0) / dt
    out = {}
    segs = sorted(set(r['seg'] for r in rows))
    for si in segs:
        R = [r for r in rows if r['seg'] == si]
        c = np.array([WT @ r['cmd'] for r in R]); a = np.array([WT @ r['xa'] for r in R])
        nc = np.linalg.norm(c, axis=1)
        m = nc > 1e-9
        if m.any():
            ch = c[m] / nc[m, None]
            al = np.sum(a[m] * ch, 1); of = np.linalg.norm(a[m] - al[:, None] * ch, axis=1)
            prog = al.sum() / nc[m].sum(); off = of.sum() / nc[m].sum()
        else:
            prog = off = None
        qq = np.array([r['qd'] for r in R])
        mot0 = float(np.sum(np.linalg.norm(a[~m], axis=1)) * dt) if (~m).any() else 0.0
        out[si] = dict(prog=None if prog is None else round(float(prog), 3), off=None if off is None else round(float(off), 3),
                       qd_pk=round(float(np.abs(qq).max()), 3), idle_motion=round(mot0, 5),
                       idle_joint=round(float(np.abs(qq[~m]).sum() * dt) if (~m).any() else 0.0, 5))
    lim = int(sum(np.any(r['q'] < kin.lower - 1e-6) or np.any(r['q'] > kin.upper + 1e-6) for r in rows))
    smin = min(float(np.linalg.svd(WT @ kin.jacobian(r['q']), compute_uv=False)[-1]) for r in rows)
    return dict(segs=out, qdd_pk=round(float(np.abs(qdd).max()), 2), jerky=int((np.abs(qdd).max(1) > 30).sum()),
                vel_viol=int((np.abs(qd).max(1) > 1.53).sum()), lim_viol=lim, nan=not all(r['fin'] for r in rows),
                smin=round(smin, 4), q_final=[round(float(v), 3) for v in rows[-1]['q']],
                ms_p99=round(float(np.percentile([r['ms'] for r in rows], 99)), 2),
                ms_max=round(float(max(r['ms'] for r in rows)), 2))


def P(name, d):
    print(f'== {name}'); print(json.dumps(d))


res = {}
WR0 = [0.0, -1.7, 0.969, 0.0, 0.0, 0.0]
WR8 = [0.0, -1.7, 0.969, 0.8, 0.0, 0.0]

# 1. tiny commands along the lost wrist axis at exact singularity (does J4 whip at full speed for a tiny stick?)
for frac in [1.0, 0.1, 0.01, 0.001]:
    l = lost_axis(WR8)
    rows = trace(WR8, _segs((2.0, O, frac * W * l), (1.0, O, O)))
    d = summarize(rows); d['J4_travel'] = round(float(rows[-1]['q'][3] - WR8[3]), 3)
    d['J4_pk_speed'] = round(float(np.abs([r['qd'][3] for r in rows]).max()), 3)
    res[f'tiny_lost_{frac}'] = d; P(f'tiny lost-axis stick {frac*100}% at exact wrist singularity (J4=0.8)', d)

# 1b. tiny FEASIBLE command at exact wrist singularity (rotation about a5 / translation): must not whip J4
for frac in [0.01]:
    z = kin.frames(np.asarray(WR8))[1]
    a5 = wa(z[4])
    rows = trace(WR8, _segs((2.0, O, frac * W * a5), (1.0, O, O)))
    d = summarize(rows); d['J4_travel'] = round(float(rows[-1]['q'][3] - WR8[3]), 3)
    res['tiny_feasible_a5_0.01'] = d; P('1% stick about a5 at exact wrist singularity', d)
    rows = trace(WR8, _segs((2.0, frac * V * X, O), (1.0, O, O)))
    d = summarize(rows); d['J4_travel'] = round(float(rows[-1]['q'][3] - WR8[3]), 3)
    res['tiny_translate_x_0.01'] = d; P('1% stick +x translation at exact wrist singularity', d)

# 1c. mixed command: mostly feasible translation + 2% lost-axis component
l = lost_axis(WR8)
rows = trace(WR8, _segs((2.0, V * X, 0.02 * W * l), (1.0, O, O)))
d = summarize(rows); d['J4_travel'] = round(float(rows[-1]['q'][3] - WR8[3]), 3)
res['translate_plus_2pct_lost'] = d; P('full +x translation + 2% lost-axis rotation at exact singularity', d)

# 2. lost-axis at exact wrist singularity with J4 centred (symmetric branches, both swings land on +-90 limits)
l = lost_axis(WR0)
rows = trace(WR0, _segs((3.0, O, W * l), (0.5, O, O)))
d = summarize(rows); res['lost_exact_J4_0'] = d; P('lost axis, exact singular, J4=0 (both branches at limits)', d)

# 3. stick wiggle ACROSS the wrist singularity along a5 (feasible) with flips every 0.2 s
q = [0.0, -1.7, 0.969, 0.0, 0.05, 0.0]
a5 = wa(kin.frames(np.asarray(q))[1][4])
rows = trace(q, _segs(*[(0.2, O, (1 if i % 2 else -1) * W * a5) for i in range(15)], (0.5, O, O)))
d = summarize(rows); res['wiggle_cross_a5'] = d; P('wiggle about a5 across J5=0 every 0.2 s', d)

# 4. long hold pushing into J5 limit / J6 limit / J1 limit then release: motion after release?
q = list(READY)
a6 = wa(kin.frames(np.asarray(q))[1][5])
rows = trace(q, _segs((8.0, O, W * a6), (3.0, O, O)))
d = summarize(rows); res['hold_J6_limit_release'] = d; P('roll into J6 limit 8 s then release 3 s', d)
rows = trace(q, _segs((8.0, O, W * Z), (3.0, O, O)))
d = summarize(rows); res['hold_yaw_limit_release'] = d; P('yaw world z 8 s (into J1/J4/J6 limits) then release', d)
rows = trace(q, _segs((8.0, -V * Z, O), (3.0, O, O)))
d = summarize(rows); res['hold_down_release'] = d; P('push world -z 8 s then release', d)
rows = trace(q, _segs((8.0, V * X, O), (0.05, -V * X, O), (3.0, O, O)))
d = summarize(rows); res['stretch_blip_release'] = d; P('push outward 8 s, 50 ms inward blip, release', d)

# 5. command reversals at the boundary: out 5 s, then flip in/out every 0.25 s
rows = trace(READY, _segs((5.0, V * X, O), *[(0.25, (-1 if i % 2 == 0 else 1) * V * X, O) for i in range(12)], (0.5, O, O)))
d = summarize(rows); res['boundary_flip'] = d; P('stretch 5 s then in/out flips every 0.25 s', d)
# reverse with a sideways component at the boundary
rows = trace(READY, _segs((5.0, V * X, O), (2.0, -V * X + V * Y, O), (0.5, O, O)))
d = summarize(rows); res['boundary_diag_in'] = d; P('stretch 5 s then diagonal inward+y', d)

# 6. exact singular starts with commands exactly along the lost direction
qs = mod.make_solver(kin, 0.01).q3_stretch
qst = [0.0, -2.3, qs, 0.0, -0.9, 0.0]
T = kin.fk(np.asarray(qst)); wc = kin.wrist_center(np.asarray(qst)) if hasattr(kin, 'wrist_center') else None
radial = wc - kin.frames(np.asarray(qst))[2][1]; radial = radial / np.linalg.norm(radial)
rows = trace(qst, _segs((2.0, V * (Rw @ radial), O), (2.0, -V * (Rw @ radial), O), (0.5, O, O)))
d = summarize(rows); res['exact_stretch_out_then_in'] = d; P('exact stretch q3s, command radial OUT then IN', d)
rows = trace(qst, _segs((2.0, -V * (Rw @ radial), O), (0.5, O, O)))
d = summarize(rows); res['exact_stretch_in'] = d; P('exact stretch q3s, command radial IN', d)

# 7. exact shoulder: put wrist centre on J1 axis. Search q2 for q3=1.34 such that wc is on J1 axis
from scipy.optimize import brentq
def wc_off(q2, q3=1.34):
    qq = np.array([0, q2, q3, 0, 0.7, 0]); fr = kin.frames(qq); z1, p1 = fr[1][0], fr[2][0]
    v = kin.wrist_center(qq) - p1; return np.cross(z1, v)[np.argmax(np.abs(np.cross(z1, v)))]
qq2 = np.linspace(-3.1, -0.01, 400); vals = [np.linalg.norm(np.cross(kin.frames(np.array([0, a, 1.34, 0, 0.7, 0]))[1][0],
        kin.wrist_center(np.array([0, a, 1.34, 0, 0.7, 0])) - kin.frames(np.array([0, a, 1.34, 0, 0.7, 0]))[2][0])) for a in qq2]
from scipy.optimize import minimize_scalar
i = int(np.argmin(vals))
r = minimize_scalar(lambda a: np.linalg.norm(np.cross(kin.frames(np.array([0, a, 1.34, 0, 0.7, 0]))[1][0],
        kin.wrist_center(np.array([0, a, 1.34, 0, 0.7, 0])) - kin.frames(np.array([0, a, 1.34, 0, 0.7, 0]))[2][0])),
        bounds=(qq2[max(i - 2, 0)], qq2[min(i + 2, len(qq2) - 1)]), method='bounded')
qsh = [0.0, float(r.x), 1.34, 0.0, 0.7, 0.0]
print('exact shoulder q2', r.x, 'dist', r.fun)
for nm, vv in [('y', Y), ('x', X), ('z', Z)]:
    rows = trace(qsh, _segs((1.5, V * vv, O), (0.5, O, O)))
    d = summarize(rows); res[f'exact_shoulder_{nm}'] = d; P(f'exact shoulder, translate world {nm}', d)
# combined: exact shoulder + exact wrist
qsw = [0.0, float(r.x), 1.34, 0.0, 0.0, 0.0]
for nm, vv, ww in [('y', V * Y, O), ('lost', O, W * lost_axis(qsw))]:
    rows = trace(qsw, _segs((2.0, vv, ww), (0.5, O, O)))
    d = summarize(rows); res[f'shoulder_wrist_{nm}'] = d; P(f'shoulder(approx)+exact wrist, cmd {nm}', d)

# 8. boot pose + lost axis and boot + every axis
for nm, vv, ww in [('lost', O, W * lost_axis([0] * 6)), ('-x', -V * X, O), ('-z', -V * Z, O), ('wy', O, W * Y)]:
    rows = trace([0] * 6, _segs((2.0, vv, ww), (0.5, O, O)))
    d = summarize(rows); res[f'boot_{nm}'] = d; P(f'boot q=0, cmd {nm}', d)

# 9. stick noise near singularity (operator rests thumb): N(0, 2% full stick) per tick for 5 s
rng = np.random.default_rng(3)
segs = [(0.05, rng.normal(0, 0.02 * V, 3), rng.normal(0, 0.02 * W, 3)) for _ in range(100)] + [(1.0, O, O)]
for nm, q in [('wrist_exact', WR8), ('ready', READY), ('boot', [0] * 6)]:
    rows = trace(q, _segs(*segs))
    d = summarize(rows)
    d['total_joint_travel'] = round(float(np.abs(np.array([r['qd'] for r in rows])).sum() * 0.01), 3)
    d['ee_net_disp_m'] = round(float(np.linalg.norm(kin.fk(rows[-1]['q'])[:3, 3] - kin.fk(np.asarray(q, float))[:3, 3])), 4)
    res[f'noise_{nm}'] = d; P(f'2% stick noise for 5 s at {nm}', d)

# 10. determinism
r1 = trace(READY, _segs((1.0, V * X, W * Y), (1.0, O, W * lost_axis(WR8))))
r2 = trace(READY, _segs((1.0, V * X, W * Y), (1.0, O, W * lost_axis(WR8))))
det = max(float(np.abs(a['q'] - b['q']).max()) for a, b in zip(r1, r2))
res['determinism_maxdiff'] = det; print('determinism max diff', det)

json.dump(res, open('cands/nlp_pose/verify/probes_out.json', 'w'), indent=1)
