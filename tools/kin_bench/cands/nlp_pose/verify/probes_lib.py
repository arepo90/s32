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

SOLVER = os.environ.get('SOLVER','cands/nlp_pose/solver.py')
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

