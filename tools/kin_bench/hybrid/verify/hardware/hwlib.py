"""Hardware-lens harness: drive a solver like the node, with optional motor lag / noise / resync,
and measure commanded-position velocity, acceleration, limit excursions, chatter.

All metrics are computed on the COMMAND stream (what goes to the motors) and, with lag, on the
simulated physical joint stream too.
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_log  # noqa: E402
import scenarios  # noqa: E402

MERGED = os.path.join(ROOT, 'hybrid/merged/solver.py')
BASE = os.path.join(ROOT, 'cands/qp_dik/solver.py')
DT = 0.01
WT = np.array([1, 1, 1, .25, .25, .25])
V, WR = scenarios.V, scenarios.W
READY = np.array(scenarios.READY)
KIN = ArmKin()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


def ramp(cur, tgt, amax):
    d = tgt - cur
    n = np.linalg.norm(d)
    return tgt.copy() if n <= amax * DT else cur + d * (amax * DT / n)


def drive(mod, q0, targets, params=None, ramped=True, settle=True, tau=None, noise=0.0,
          resync_at=(), q_offset=None, seed=0, world=True, node=False):
    """targets: list of per-tick target twists (6,) in WORLD frame (or base if world=False);
    None entries = node 'released' (zero target). tau: first-order motor lag (s) and the solver
    is fed the lagged (measured) q instead of its own output. noise: gaussian enc noise (rad).
    resync_at: ticks where the node calls reset(q_meas) (as after a hold).
    node=True: apply the real node's release protocol (0.5 s zero twist then hold + reset).
    Returns dict of arrays: C (commands, n+1 x 6), M (measured/physical), T (twists)."""
    rng = np.random.default_rng(seed)
    s = mod.make_solver(KIN, DT, **(params or {}))
    q0 = np.asarray(q0, float)
    s.reset(q0.copy())
    Rw = KIN.R_world_base
    cmd = np.zeros(6)
    c = q0.copy()             # command stream
    m = q0.copy()             # physical joint
    C, M, T = [c.copy()], [m.copy()], []
    a = 1.0 - np.exp(-DT / tau) if tau else 1.0
    rel_ticks, held = 0, False
    for k, tg in enumerate(targets):
        tgt = np.zeros(6) if tg is None else (np.concatenate([Rw.T @ tg[:3], Rw.T @ tg[3:]]) if world else np.asarray(tg, float))
        if ramped:
            cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
        else:
            cmd = tgt.copy()
        tw = cmd.copy()
        meas = m + (rng.normal(0, noise, 6) if noise else 0.0)
        if q_offset is not None:
            meas = meas + q_offset
        qin = meas if tau else c
        if k in resync_at:
            s.reset(qin.copy())
        if node:
            if not np.any(np.abs(cmd) > 0):
                rel_ticks += 1
                if rel_ticks > 50:
                    if not held:
                        s.reset(qin.copy())
                        held = True
                    C.append(c.copy()); m = m + a * (c - m); M.append(m.copy()); T.append(tw)
                    continue
            else:
                rel_ticks, held = 0, False
        c = np.asarray(s.step(qin.copy(), tw), float).reshape(6)
        m = m + a * (c - m) if tau else c.copy()
        C.append(c.copy())
        M.append(m.copy())
        T.append(tw.copy())
    return dict(C=np.array(C), M=np.array(M), T=np.array(T), solver=s)


def hw_metrics(X, kin=KIN, label=''):
    """velocity / acceleration / limit / chatter metrics of a position stream X (n x 6)."""
    if not np.all(np.isfinite(X)):
        return dict(nonfinite=True)
    qd = np.diff(X, axis=0) / DT
    qdd = np.diff(qd, axis=0) / DT
    lim = np.maximum(kin.lower - X, X - kin.upper).max(axis=1)
    # chatter: sign flips of qd with |qd| > 0.05 rad/s on both sides, per joint
    fl = 0
    for j in range(6):
        v = qd[:, j]
        sg = np.sign(np.where(np.abs(v) > 0.05, v, 0))
        nz = sg[sg != 0]
        fl = max(fl, int(np.sum(nz[1:] != nz[:-1])))
    return dict(vmax=float(np.abs(qd).max()), vviol=int(np.sum(np.any(np.abs(qd) > 1.5 * 1.0001, axis=1))),
                amax=float(np.abs(qdd).max()) if len(qdd) else 0.0,
                a_gt25=int(np.sum(np.any(np.abs(qdd) > 25.0, axis=1))) if len(qdd) else 0,
                a_gt50=int(np.sum(np.any(np.abs(qdd) > 50.0, axis=1))) if len(qdd) else 0,
                lim_exc=float(max(lim.max(), 0.0)), flips=fl,
                argmax_a=int(np.unravel_index(np.argmax(np.abs(qdd)), qdd.shape)[0]) if len(qdd) else -1)


def progress(C, T):
    """progress along command (bench definition), measured on stream C with twists T (base frame)."""
    cd = al = 0.0
    for k in range(len(T)):
        Ta, Tb = KIN.fk(C[k]), KIN.fk(C[k + 1])
        xa = WT * np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
        wc = WT * T[k] * DT
        nc = np.linalg.norm(wc)
        if nc > 1e-6:
            cd += nc
            al += float(xa @ wc) / nc
    return al / cd if cd else None


def segs(seglist):
    """[(dur, v_world3, w_world3)] -> per-tick target list."""
    out = []
    for dur, v, w in seglist:
        tw = None if (v is None) else np.concatenate([np.asarray(v, float), np.asarray(w, float)])
        if tw is not None and not np.any(tw):
            tw = None
        out += [tw] * int(round(dur / DT))
    return out
