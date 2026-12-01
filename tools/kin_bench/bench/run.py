#!/usr/bin/env python3
"""Benchmark a servo solver against the singularity scenarios.

    python3 run.py path/to/solver.py [--only a,b] [--params '{"k": 1}'] [--json out.json] [--segments]

Solver contract (plain Python file):

    def make_solver(kin, dt, **params) -> obj
    obj.reset(q0: np.ndarray[6]) -> None
    obj.step(q: np.ndarray[6], twist: np.ndarray[6]) -> np.ndarray[6]   # next joint command

``q`` is the solver's own previous output (open-loop integrated command, exactly
like the real system where /joint_states is the command stream). ``twist`` is
[v; w] of Link6 in base_link (m/s, rad/s). The harness measures what the joints
ACTUALLY did via FK finite differences, so nothing a solver reports is trusted.

Metrics (weighted twist norm: angular x L, L = 0.25 m):
  progress   achieved motion along the commanded direction / commanded motion (1 = perfect)
  off        unwanted motion orthogonal to the command / commanded motion (0 = perfect)
  stuck      fraction of command ticks with per-tick progress < 0.1
  drift      motion while the command is zero (m-equivalent, should be 0)
  qd_pk      peak |joint velocity| (rad/s), vel_viol = ticks above 1.02 * vmax (1.5 rad/s)
  qdd_pk     peak |joint acceleration| (rad/s^2), jerky = ticks above 30 rad/s^2
  lim_viol   ticks with a joint outside its URDF limits (must be 0)
  smin       min weighted-Jacobian singular value visited (did it go near/through a singularity)
  pos_err/ori_err  final error vs the ideal integrated command (only meaningful if feasible)
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kin import ArmKin, rot_exp, rot_log  # noqa: E402
import scenarios  # noqa: E402

DT = 0.01
L = 0.25
WT = np.diag([1, 1, 1, L, L, L])
A_LIN, A_ANG = 1.5, 5.0   # stick ramp limits (m/s^2, rad/s^2)


def load_solver(path):
    spec = importlib.util.spec_from_file_location('cand_solver', path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


def ramp(cur, tgt, amax):
    d = tgt - cur
    n = np.linalg.norm(d)
    lim = amax * DT
    return tgt.copy() if n <= lim else cur + d * (lim / n)


def run_scenario(mod, kin, sc, params):
    solver = mod.make_solver(kin, DT, **params)
    q = np.asarray(sc['q0'], float).copy()
    solver.reset(q.copy())
    Rw = kin.R_world_base
    T0 = kin.fk(q)
    p_ref, R_ref = T0[:3, 3].copy(), T0[:3, :3].copy()
    cmd = np.zeros(6)
    qd_prev = np.zeros(6)
    m = dict(cmd_dist=0.0, along_dist=0.0, off_dist=0.0, drift=0.0, stuck=0, cmd_ticks=0,
             qd_pk=0.0, vel_viol=0, qdd_pk=0.0, jerky=0, lim_viol=0, nan=False, smin=np.inf,
             max_lim_excess=0.0)
    seg_out, times = [], []
    for si, (dur, vw, ww) in enumerate(sc['segs']):
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        s = dict(cmd=0.0, along=0.0, off=0.0)
        for _ in range(int(round(dur / DT))):
            cmd = np.concatenate([ramp(cmd[:3], tgt[:3], A_LIN), ramp(cmd[3:], tgt[3:], A_ANG)])
            t0 = time.perf_counter()
            try:
                qn = np.asarray(solver.step(q.copy(), cmd.copy()), float).reshape(6)
            except Exception as e:  # noqa: BLE001
                m['nan'] = True
                m['error'] = f'{type(e).__name__}: {e}'
                break
            times.append(time.perf_counter() - t0)
            if not np.all(np.isfinite(qn)):
                m['nan'] = True
                break
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / DT])
            wa, wc = WT @ xa, WT @ cmd
            nc = np.linalg.norm(wc)
            if nc > 0.01:
                c_hat = wc / nc
                al = float(wa @ c_hat)
                of = float(np.linalg.norm(wa - al * c_hat))
                m['cmd_dist'] += nc * DT
                m['along_dist'] += al * DT
                m['off_dist'] += of * DT
                m['cmd_ticks'] += 1
                m['stuck'] += int(al / nc < 0.1)
                s['cmd'] += nc * DT
                s['along'] += al * DT
                s['off'] += of * DT
            elif nc < 1e-9:
                m['drift'] += float(np.linalg.norm(wa)) * DT
            qd = (qn - q) / DT
            m['qd_pk'] = max(m['qd_pk'], float(np.max(np.abs(qd))))
            m['vel_viol'] += int(np.any(np.abs(qd) > 1.02 * kin.vmax))
            qdd = np.max(np.abs(qd - qd_prev)) / DT
            m['qdd_pk'] = max(m['qdd_pk'], float(qdd))
            m['jerky'] += int(qdd > 30.0)
            qd_prev = qd
            exc = max(float(np.max(kin.lower - qn)), float(np.max(qn - kin.upper)), 0.0)
            m['max_lim_excess'] = max(m['max_lim_excess'], exc)
            m['lim_viol'] += int(exc > 1e-6)
            m['smin'] = min(m['smin'], float(np.linalg.svd(WT @ kin.jacobian(qn), compute_uv=False)[-1]))
            p_ref = p_ref + cmd[:3] * DT
            R_ref = rot_exp(cmd[3:] * DT) @ R_ref
            q = qn
        seg_out.append(dict(i=si, dur=dur, progress=s['along'] / s['cmd'] if s['cmd'] > 1e-9 else None,
                            off=s['off'] / s['cmd'] if s['cmd'] > 1e-9 else None))
        if m['nan']:
            break
    Tf = kin.fk(q)
    cd = max(m['cmd_dist'], 1e-9)
    out = dict(progress=m['along_dist'] / cd, off=m['off_dist'] / cd,
               stuck=m['stuck'] / max(m['cmd_ticks'], 1), drift=m['drift'],
               qd_pk=m['qd_pk'], vel_viol=m['vel_viol'], qdd_pk=m['qdd_pk'], jerky=m['jerky'],
               lim_viol=m['lim_viol'], max_lim_excess=m['max_lim_excess'], nan=m['nan'],
               smin=m['smin'], pos_err=float(np.linalg.norm(p_ref - Tf[:3, 3])),
               ori_err=float(np.linalg.norm(rot_log(R_ref @ Tf[:3, :3].T))),
               ms_med=1e3 * float(np.median(times)) if times else None,
               ms_p99=1e3 * float(np.percentile(times, 99)) if times else None,
               q_final=[round(float(v), 4) for v in q], segments=seg_out)
    if 'error' in m:
        out['error'] = m['error']
    return out


def fmt(v):
    if v is None:
        return '   -  '
    if isinstance(v, bool):
        return '  NaN ' if v else '   ok '
    if isinstance(v, int):
        return f'{v:6d}'
    if math.isinf(v):
        return '  inf '
    return f'{v:6.3f}' if abs(v) < 100 else f'{v:6.0f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solver')
    ap.add_argument('--only', default='')
    ap.add_argument('--params', default='{}')
    ap.add_argument('--json', default='')
    ap.add_argument('--segments', action='store_true')
    ap.add_argument('--scenario-file', default='', help='alternate scenario module path (default: bench/scenarios.py)')
    a = ap.parse_args()
    kin = ArmKin()
    mod = load_solver(a.solver)
    if a.scenario_file:
        spec = importlib.util.spec_from_file_location('alt_scenarios', a.scenario_file)
        alt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alt)
        scs = alt.build(kin)
    else:
        scs = scenarios.build(kin)
    names = [n for n in scs if not a.only or n in a.only.split(',')]
    params = json.loads(a.params)
    cols = ['progress', 'off', 'stuck', 'drift', 'qd_pk', 'vel_viol', 'qdd_pk', 'jerky',
            'lim_viol', 'nan', 'smin', 'pos_err', 'ori_err', 'ms_p99']
    print(f'{"scenario":22s}' + ''.join(f'{c[:6]:>7s}' for c in cols))
    res = {}
    for n in names:
        r = run_scenario(mod, kin, scs[n], params)
        res[n] = r
        print(f'{n:22s}' + ''.join(' ' + fmt(r[c]) for c in cols) + (f'  ERR {r["error"]}' if 'error' in r else ''))
        if a.segments:
            print('    segs: ' + ' | '.join(
                f'{s["i"]}:{fmt(s["progress"]).strip()}/{fmt(s["off"]).strip()}' for s in r['segments']))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(solver=a.solver, params=params, results=res), f, indent=1)


if __name__ == '__main__':
    main()
