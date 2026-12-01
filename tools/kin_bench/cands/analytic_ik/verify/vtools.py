"""Verifier helpers: traced scenario runner (mirrors bench/run.py metrics but keeps per-tick data)."""
import os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_exp, rot_log  # noqa
import run  # noqa
SOLVER = os.path.join(ROOT, 'cands', 'analytic_ik', 'solver.py')
L = 0.25
WT = np.diag([1, 1, 1, L, L, L])


def load():
    return run.load_solver(SOLVER)


def traced(mod, kin, q0, segs, dt=0.01, params=None, world=True, ramp=True, thresh=1e-12):
    """segs: list of (dur, v, w) (world frame if world). Returns dict of per-tick arrays."""
    params = params or {}
    s = mod.make_solver(kin, dt, **params)
    q = np.asarray(q0, float).copy()
    s.reset(q.copy())
    Rw = kin.R_world_base
    cmd = np.zeros(6)
    T = dict(q=[q.copy()], cmd=[], al=[], off=[], nc=[], seg=[], ms=[], qd=[], qdd=[])
    qdp = np.zeros(6)
    for si, (dur, vw, ww) in enumerate(segs):
        vw, ww = np.asarray(vw, float), np.asarray(ww, float)
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww]) if world else np.concatenate([vw, ww])
        for _ in range(int(round(dur / dt))):
            if ramp:
                cmd = np.concatenate([_ramp(cmd[:3], tgt[:3], 1.5 * dt), _ramp(cmd[3:], tgt[3:], 5.0 * dt)])
            else:
                cmd = tgt.copy()
            t0 = time.perf_counter()
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
            T['ms'].append(1e3 * (time.perf_counter() - t0))
            if not np.all(np.isfinite(qn)):
                T['nan'] = True
                return _fin(T)
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt])
            wa, wc = WT @ xa, WT @ cmd
            nc = np.linalg.norm(wc)
            if nc > thresh:
                ch = wc / nc
                al = float(wa @ ch); of = float(np.linalg.norm(wa - al * ch))
            else:
                al = 0.0; of = float(np.linalg.norm(wa))
            qd = (qn - q) / dt
            T['qdd'].append(float(np.max(np.abs(qd - qdp))) / dt); qdp = qd
            T['qd'].append(qd); T['al'].append(al); T['off'].append(of); T['nc'].append(nc); T['seg'].append(si)
            T['cmd'].append(cmd.copy())
            q = qn
            T['q'].append(q.copy())
    return _fin(T)


def _fin(T):
    for k in ('q', 'al', 'off', 'nc', 'seg', 'ms', 'qd', 'qdd', 'cmd'):
        T[k] = np.array(T[k])
    return T


def _ramp(cur, tgt, lim):
    d = tgt - cur
    n = np.linalg.norm(d)
    return tgt.copy() if n <= lim else cur + d * (lim / n)


def seg_summary(T, kin, dt=0.01):
    out = []
    for si in np.unique(T['seg']):
        m = T['seg'] == si
        cd = T['nc'][m].sum() * dt
        out.append(dict(seg=int(si), cmd=cd, prog=(T['al'][m].sum() * dt / cd) if cd > 1e-12 else None,
                        off=(T['off'][m].sum() * dt / cd) if cd > 1e-12 else None,
                        off_abs=T['off'][m].sum() * dt, off_pk=float(T['off'][m].max()),
                        qd_pk=float(np.abs(T['qd'][m]).max())))
    return out


def lim_viol(T, kin):
    q = T['q']
    return int(np.sum(np.any((q < kin.lower - 1e-6) | (q > kin.upper + 1e-6), axis=1)))
