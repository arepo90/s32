#!/usr/bin/env python3
"""Release gates for the qp_dik hybrid (and any solver with the bench contract).

    python3 hybrid/gates.py <solver.py> [--full] [--json out.json] [--baseline base.json] [--params '{}']

Quick (~2-4 min): visible + holdout sets and the targeted probes below.
--full adds: sweep seed 77 (n=200) and trapfind (spec/strict traps over 2880 cases).
Run from the scratchpad root, niced:  nice -n 19 env OMP_NUM_THREADS=1 python3 hybrid/gates.py ...

Every probe drives the solver like the real node: 100 Hz, world-frame stick
command ramped at 1.5 m/s^2 / 5 rad/s^2 (unless noted "unramped"), and on
release keeps stepping the solver with a zero twist for up to 0.5 s.

Probe metrics (W = diag(1,1,1,.25,.25,.25) weights the tool twist):
  progress / off      as bench/run.py (achieved along command / commanded; unwanted / commanded)
  whip                joint travel sum|dq| (rad) per weighted tool motion (m-eq) -> rad/m;
                      nominal motion is ~4, a wrist whip for a tiny stick is 100s
  creep_m             tool translation while a command is blocked (e.g. rolling into the J6 stop)
  stop_qdd            peak |qdd| (rad/s^2) in the 0.5 s after an UNRAMPED release
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_log  # noqa: E402
import run as bench_run  # noqa: E402
import scenarios  # noqa: E402

DT = 0.01
W = np.diag([1, 1, 1, .25, .25, .25])
V, WR = scenarios.V, scenarios.W
READY = np.array(scenarios.READY)
X, Y, Z = np.eye(3)
O = np.zeros(3)

# gate -> (metric, op, threshold)   absolute pass criteria
THRESH = {
    'visible.progress': ('>=', 0.88), 'visible.violations': ('==', 0),
    'holdout.progress': ('>=', 0.78), 'holdout.violations': ('==', 0),
    'push_inward.min': ('>=', 0.80),
    'fine.whip_max': ('<=', 15.0), 'fine.progress_min': ('>=', 0.70),
    'j6_hold.creep_m': ('<=', 0.01),
    'boot_yaw.translation_m': ('<=', 0.02), 'boot_yaw.progress': ('>=', 0.60),
    'boot_random.progress': ('>=', 0.75),
    'shoulder_wrist.progress': ('>=', 0.50),
    'zero_stop.stop_qdd': ('<=', 25.0), 'zero_stop.residual_rad': ('<=', 1e-3),
    'nan_twist.ok': ('==', 1), 'oor_q0.ok': ('==', 1),
    'chatter.progress': ('>=', 0.70),
    'sweep77.progress_mean': ('>=', 0.80), 'sweep77.violations': ('==', 0),
    'trap.spec_traps': ('<=', 60), 'trap.strict_traps': ('==', 0),
}
HIGHER_BETTER = ('progress', 'ok', 'min')


def load(path):
    spec = importlib.util.spec_from_file_location('gate_solver', path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


def ramp(cur, tgt, amax):
    d = tgt - cur
    n = np.linalg.norm(d)
    return tgt.copy() if n <= amax * DT else cur + d * (amax * DT / n)


def episode(mod, kin, q0, segs, params, ramped=True, settle=True, inject=None):
    """Drive like the node. segs: [(dur, v_world, w_world)]. Returns per-tick arrays."""
    s = mod.make_solver(kin, DT, **params)
    q = np.asarray(q0, float).copy()
    s.reset(q.copy())
    Rw = kin.R_world_base
    cmd = np.zeros(6)
    Q, C = [q.copy()], []
    t = 0
    for dur, v, w in segs:
        tgt = np.concatenate([Rw.T @ v, Rw.T @ w])
        for _ in range(int(round(dur / DT))):
            cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)]) if ramped else tgt.copy()
            tw = cmd.copy()
            if inject is not None and t == inject:
                tw[:] = np.nan
            if not np.any(cmd) and settle:
                tw = np.zeros(6)
            q = np.asarray(s.step(q.copy(), tw), float).reshape(6)
            Q.append(q.copy())
            C.append(cmd.copy())
            t += 1
    return np.array(Q), np.array(C)


def metrics(kin, Q, C, sl=slice(None)):
    """progress/off/whip over ticks in slice sl (only ticks with a command)."""
    idx = np.arange(len(C))[sl]
    cd = al = of = jt = tm = 0.0
    for k in idx:
        Ta, Tb = kin.fk(Q[k]), kin.fk(Q[k + 1])
        xa = W @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
        jt += float(np.sum(np.abs(Q[k + 1] - Q[k])))
        tm += float(np.linalg.norm(xa))
        wc = W @ C[k] * DT
        nc = np.linalg.norm(wc)
        if nc > 1e-4 * DT:
            a = float(xa @ wc) / nc
            cd += nc
            al += a
            of += float(np.linalg.norm(xa - a * wc / nc))
    return dict(progress=al / cd if cd else None, off=of / cd if cd else None, whip=jt / max(tm, 1e-6))


def violations(kin, Q):
    if not np.all(np.isfinite(Q)):
        return 999
    qd = np.diff(Q, axis=0) / DT
    lim = int(np.sum(np.any((Q < kin.lower - 1e-6) | (Q > kin.upper + 1e-6), axis=1)))
    vel = int(np.sum(np.any(np.abs(qd) > 1.02 * kin.vmax, axis=1)))
    return lim + vel


def suite(mod, path, kin, params, full):
    out = {}

    def setset(name, scfile):
        scs = (scenarios.build(kin) if scfile is None else _alt(scfile).build(kin))
        res = {n: bench_run.run_scenario(mod, kin, sc, params) for n, sc in scs.items()}
        out[f'{name}.progress'] = float(np.mean([r['progress'] for r in res.values()]))
        out[f'{name}.off'] = float(np.mean([r['off'] for r in res.values()]))
        out[f'{name}.stuck'] = float(np.mean([r['stuck'] for r in res.values()]))
        out[f'{name}.violations'] = int(sum(r['lim_viol'] + r['vel_viol'] + 999 * r['nan'] for r in res.values()))
        for n, r in res.items():
            out[f'{name}.{n}'] = round(r['progress'], 3)
        return res

    setset('visible', None)
    hold = setset('holdout', os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
    out['chatter.progress'] = hold['chatter_wrist']['progress']
    out['boot_random.progress'] = hold['random_holdout_boot']['progress']

    # push-duration sweep: push outward d seconds from READY, then inward 2 s
    inward = []
    for d in (2, 5, 8, 12):
        Q, C = episode(mod, kin, READY, [(d, V * X, O), (2.0, -V * X, O)], params)
        n0 = int(d / DT)
        inward.append(metrics(kin, Q, C, slice(n0, n0 + 200))['progress'])
        out['push_inward.violations'] = out.get('push_inward.violations', 0) + violations(kin, Q)
    out['push_inward.min'] = float(min(inward))
    out['push_inward.each'] = [round(v, 3) for v in inward]

    # fine stick near a straight wrist: 1%, 3%, 10% of full stick, translation + rotation
    q0 = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0])
    whips, progs = [], []
    for s in (0.01, 0.03, 0.10):
        for v, w in ((s * V * Y, O), (O, s * WR * Z), (O, s * WR * X), (-s * V * Z, O)):
            Q, C = episode(mod, kin, q0, [(1.5, v, w)], params)
            m = metrics(kin, Q, C)
            whips.append(m['whip'])
            progs.append(m['progress'])
    out['fine.whip_max'] = float(max(whips))
    out['fine.progress_min'] = float(min(progs))
    out['fine.progress_mean'] = float(np.mean(progs))

    # roll into the J6 stop for 10 s: tool must not creep
    a6 = kin.R_world_base @ kin.frames(READY)[1][5]
    Q, C = episode(mod, kin, READY, [(10.0, O, WR * a6)], params)
    hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
    if hit is None:
        out['j6_hold.creep_m'] = 0.0
    else:
        out['j6_hold.creep_m'] = float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3]))

    # yaw from the q=0 boot pose: tool should rotate, not translate
    Q, C = episode(mod, kin, np.zeros(6), [(2.0, O, WR * Z)], params)
    out['boot_yaw.translation_m'] = float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3]))
    out['boot_yaw.progress'] = metrics(kin, Q, C)['progress']

    # wrist centre exactly on the J1 axis AND straight wrist, lateral command
    qs = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0])
    Q, C = episode(mod, kin, qs, [(1.5, V * Y, O), (1.5, -V * Y, O)], params)
    out['shoulder_wrist.progress'] = metrics(kin, Q, C)['progress']
    out['shoulder_wrist.whip'] = metrics(kin, Q, C)['whip']

    # unramped release: full +x 1 s then instant zero; brake within 0.5 s
    Q, C = episode(mod, kin, READY, [(1.0, V * X, O), (0.5, O, O), (0.5, O, O)], params, ramped=False)
    qd = np.diff(Q, axis=0) / DT
    qdd = np.abs(np.diff(qd, axis=0)) / DT
    out['zero_stop.stop_qdd'] = float(np.max(qdd[99:150]))
    out['zero_stop.residual_rad'] = float(np.max(np.abs(Q[-1] - Q[-51])))

    # NaN twist for one tick mid-motion: finite output, keeps working afterwards
    try:
        Q, C = episode(mod, kin, READY, [(0.5, V * X, O), (1.0, V * X, O)], params, inject=30)
        ok = bool(np.all(np.isfinite(Q))) and metrics(kin, Q, C, slice(80, 150))['progress'] > 0.8
    except Exception:  # noqa: BLE001
        ok = False
    out['nan_twist.ok'] = int(ok)

    # q0 outside the limits (J3 0.05 above upper): no exception, no jump, ends inside limits
    try:
        q0 = READY.copy()
        q0[2] = kin.upper[2] + 0.05
        Q, C = episode(mod, kin, q0, [(1.0, V * Z, O)], params)
        jump = float(np.max(np.abs(np.diff(Q, axis=0))))
        ok = bool(np.all(np.isfinite(Q))) and jump <= 1.02 * 1.5 * DT and Q[-1][2] <= kin.upper[2] + 1e-6
    except Exception:  # noqa: BLE001
        ok = False
    out['oor_q0.ok'] = int(ok)

    if full:
        tag = os.path.splitext(os.path.basename(path))[0] + '_' + str(abs(hash(os.path.abspath(path))) % 10000)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        sj = os.path.join(ROOT, 'hybrid', f'_sweep77_{tag}.json')
        subprocess.run(['nice', '-n', '19', sys.executable, os.path.join(ROOT, 'bench', 'sweep.py'), path,
                        '--n', '200', '--seed', '77', '--params', json.dumps(params), '--json', sj],
                       check=True, cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
        agg = json.load(open(sj))['aggregate']
        out['sweep77.progress_mean'] = agg['progress_mean']
        out['sweep77.off_mean'] = agg['off_mean']
        out['sweep77.stuck_mean'] = agg['stuck_mean']
        out['sweep77.violations'] = agg['nan'] + agg['episodes_with_lim_viol'] + agg['episodes_with_vel_viol']
        tj = os.path.join(ROOT, 'hybrid', f'_trap_{tag}.json')
        r = subprocess.run(['nice', '-n', '19', sys.executable, os.path.join(ROOT, 'trap', 'trapfind.py'), path,
                            '--out', tj, '--workers', '2', '--params', json.dumps(params)],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        out.update(_trap_summary(r.stdout))
    return out


def _trap_summary(text):
    """Parse trapfind's 'ALL' rows: spec traps, strict traps, stuck, off."""
    out, section = {}, None
    for line in text.splitlines():
        if line.startswith('-- spec'):
            section = 'spec'
        elif line.startswith('-- strict'):
            section = 'strict'
        elif line.startswith('ALL') and section:
            f = line.split()
            # label n prog off stuck TRAP Tpath Tstrict SLOW Sstrict nan limv
            if section == 'spec':
                out['trap.progress'] = float(f[2])
                out['trap.off'] = float(f[3])
                out['trap.stuck'] = int(f[4])
                out['trap.spec_traps'] = int(f[5])
                out['trap.strict_traps'] = int(f[7])
                out['trap.violations'] = int(f[10]) + int(f[11])
    if not out:
        out['trap.error'] = text[-500:]
    return out


def _alt(path):
    spec = importlib.util.spec_from_file_location('alt_sc', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def verdict(card, base=None, tol=0.02):
    rows, fails = [], []
    for k in sorted(card):
        v = card[k]
        status = ''
        if k in THRESH and isinstance(v, (int, float)):
            op, th = THRESH[k]
            ok = {'>=': v >= th, '<=': v <= th, '==': v == th}[op]
            status = 'PASS' if ok else 'FAIL'
            if not ok:
                fails.append(k)
        reg = ''
        if base and k in base and isinstance(v, (int, float)) and isinstance(base[k], (int, float)):
            d = v - base[k]
            hb = any(t in k for t in HIGHER_BETTER) and 'off' not in k
            worse = (d < -tol) if hb else (d > tol * max(1.0, abs(base[k])))
            reg = f'{"REGRESS " if worse else ""}base={base[k]:.4g}' if abs(d) > 1e-9 else ''
        rows.append(f'{k:34s} {v if not isinstance(v, float) else round(v, 4)!s:>12} {status:5s} {reg}')
    return rows, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solver')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--json', default='')
    ap.add_argument('--baseline', default='')
    ap.add_argument('--params', default='{}')
    a = ap.parse_args()
    kin = ArmKin()
    mod = load(a.solver)
    card = suite(mod, os.path.abspath(a.solver), kin, json.loads(a.params), a.full)
    base = json.load(open(a.baseline)) if a.baseline else None
    rows, fails = verdict(card, base)
    print('\n'.join(rows))
    print(f'GATES: {"ALL PASS" if not fails else "FAIL: " + ", ".join(fails)}')
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(card, f, indent=1)


if __name__ == '__main__':
    main()
