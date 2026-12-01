#!/usr/bin/env python3
"""Stuck-case finder for the dicerox Cartesian joystick servo.

Separates LEGITIMATE stops (joint limit / workspace boundary / big reconfiguration needed)
from SOLVER TRAPS (a feasible nearby motion exists but the solver outputs ~zero motion).

Usage (always run niced, single-threaded BLAS, <= 2 workers):
    E="nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    $E python3 trap/trapfind.py build [--workers 2]          # sample cases + oracle -> trap/cases.json
    $E python3 trap/trapfind.py validate                     # oracle sanity checks on hand-made cases
    $E python3 trap/trapfind.py <solver.py> --out trap/res_<name>.json [--workers 2]
           [--configs 0:160] [--params '{}'] [--cats driven,limit]

Case = (q0, one of 18 joystick commands). Commands are world-frame (z up):
  +/-x,y,z at 0.15 m/s; +/-roll,pitch,yaw (world axes) at 0.5 rad/s;
  +/-tool_x,y,z (Link6 axes at q0, converted to a world vector) at 0.5 rad/s.

ORACLE (per case, cached in cases.json):
  progress1 / off1   first-order: lsq_linear min ||Jw dq - cw h|| (angular rows x0.25),
                     h = 0.1 s, box = [max(-vmax h, lo-q), min(vmax h, hi-q)].
  progress1_nolim    same with the velocity box only.
  reach_lim / reach_rel  bounded nonlinear IK to the q0 pose moved by the command for
                     tau = 0.3 s (4.5 cm / 0.15 rad); success = <1 mm and <0.01 rad;
                     dq_inf of the nearest success. rel = limits widened by 1 rad.
  label: FEASIBLE_1ST (progress1>=0.7) | RECONFIG_NEAR (reach_lim, dq_inf<=0.6)
         | RECONFIG_FAR (reach_lim, dq_inf>0.6) | BLOCKED_LIMIT (only reach_rel)
         | BLOCKED_WORKSPACE (neither).

RUNNER: each case from a freshly reset solver, 1.0 s of the ramped command through
bench/run.run_scenario (as two segments 0.3 s + 0.7 s of the same command, so the ramp is
continuous; 'progress' is the full 1.0 s value, p_early the first 0.3 s).
  TRAP: progress < 0.15 and label in {FEASIBLE_1ST, RECONFIG_NEAR}
  SLOW: label FEASIBLE_1ST and 0.15 <= progress < 0.5
  label_strict: FEASIBLE_1ST only if ALSO the 0.3 s target is reachable within limits with
               dq_inf <= 0.6; otherwise the reach label (NEAR/FAR/BLOCKED_*). Removes cases whose
               first-order feasibility dies within millimetres (limit 1-2 cm away, workspace edge,
               exact-singularity artefacts such as roll at q=0).
  trap_strict: progress < 0.15 and p_early < 0.15 and label_strict in {FEASIBLE_1ST, RECONFIG_NEAR}
               (high confidence: a nearby sustained motion exists and the solver froze).
  trap_path:   TRAP and p_early < 0.15 and reach_lim.path_frac >= 0.5 (path continuation in 10
               substeps tracks at least half of the 0.3 s commanded path within limits; includes
               near-singular continuous paths that need > 0.6 rad of joint travel).
"""

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore', message='A NumPy version')

import numpy as np  # noqa: E402
from scipy.optimize import least_squares, lsq_linear  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(os.path.dirname(HERE), 'bench')
sys.path.insert(0, BENCH)
from kin import ArmKin, rot_exp, rot_log  # noqa: E402
import run as benchrun  # noqa: E402
import scenarios  # noqa: E402

INTERIM = '/home/arepo/s32/src/arm_servo/arm_servo/solvers/null_escape.py'
CASES_PATH = os.path.join(HERE, 'cases.json')

DT = 0.01
V, W = 0.15, 0.5
L = 0.25
WT = np.diag([1, 1, 1, L, L, L])
H = 0.1             # first-order horizon (s)
TAU = 0.3           # reachability horizon (s)
NEAR_DQ = 0.6       # rad, RECONFIG_NEAR / FAR split
POS_TOL, ORI_TOL = 1e-3, 1e-2
RELAX = 1.0         # rad, relaxed-limit widening
NEAR_LIM = 0.03     # rad, "at/near a limit"
READY = [0.0, -1.7, 0.969, 0.0, -0.9, 0.0]
Q3_STRETCH = 2.9727
TRAP_P, SLOW_P = 0.15, 0.5
PATH_MIN = 0.5      # trap_path: >= this fraction of the 0.3 s path is continuously trackable
LABELS = ['FEASIBLE_1ST', 'RECONFIG_NEAR', 'RECONFIG_FAR', 'BLOCKED_LIMIT', 'BLOCKED_WORKSPACE']

CMD_NAMES = ['+x', '-x', '+y', '-y', '+z', '-z',
             '+roll', '-roll', '+pitch', '-pitch', '+yaw', '-yaw',
             '+tool_x', '-tool_x', '+tool_y', '-tool_y', '+tool_z', '-tool_z']


# ----------------------------------------------------------------------------- commands
def command_world(kin, q0, name):
    """-> (v_world[3], w_world[3]) for a joystick command name at configuration q0."""
    s = 1.0 if name[0] == '+' else -1.0
    key = name[1:]
    v, w = np.zeros(3), np.zeros(3)
    if key in ('x', 'y', 'z'):
        v['xyz'.index(key)] = s * V
    elif key in ('roll', 'pitch', 'yaw'):
        w[['roll', 'pitch', 'yaw'].index(key)] = s * W
    else:  # tool_x/y/z: Link6 axis (base) -> world
        k = 'xyz'.index(key[-1])
        R = kin.fk(np.asarray(q0, float))[:3, :3]
        w = s * W * (kin.R_world_base @ R[:, k])
    return v, w


def world_to_base(kin, v_w, w_w):
    Rw = kin.R_world_base
    return np.concatenate([Rw.T @ np.asarray(v_w, float), Rw.T @ np.asarray(w_w, float)])


# ----------------------------------------------------------------------------- oracle
def first_order(Jw, cw, lb, ub):
    ub = np.maximum(ub, lb + 1e-12)
    r = lsq_linear(Jw, cw * H, bounds=(lb, ub), method='bvls')
    dx = Jw @ r.x
    n2 = float(cw @ cw)
    al = float(cw @ dx) / n2
    off = float(np.linalg.norm(dx - al * cw)) / np.sqrt(n2)
    return al / H, off / H, r.x


def _Jl_inv(phi):
    th = np.linalg.norm(phi)
    K = np.array([[0, -phi[2], phi[1]], [phi[2], 0, -phi[0]], [-phi[1], phi[0], 0]])
    if th < 1e-6:
        return np.eye(3) - 0.5 * K + K @ K / 12.0
    return np.eye(3) - 0.5 * K + (1.0 / th ** 2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * (K @ K)


def ik_solve(kin, Tt, seed, lo, hi):
    pt, Rt = Tt[:3, 3], Tt[:3, :3]

    def res(q):
        T = kin.fk(q)
        return np.concatenate([T[:3, 3] - pt, L * rot_log(T[:3, :3] @ Rt.T)])

    def jac(q):
        T, z, p = kin.frames(q)
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(z[i], T[:3, 3] - p[i])
            J[3:, i] = z[i]
        phi = rot_log(T[:3, :3] @ Rt.T)
        return np.vstack([J[:3], L * _Jl_inv(phi) @ J[3:]])

    x0 = np.clip(seed, lo, hi)
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), method='trf',
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=60)
    T = kin.fk(r.x)
    pe = float(np.linalg.norm(T[:3, 3] - pt))
    oe = float(np.linalg.norm(rot_log(T[:3, :3] @ Rt.T)))
    return r.x, pe, oe


def make_seeds(q0, rng):
    q0 = np.asarray(q0, float)
    seeds = [q0.copy()]
    seeds += [q0 + rng.uniform(-0.15, 0.15, 6) for _ in range(3)]
    seeds += [q0 + rng.uniform(-0.5, 0.5, 6) for _ in range(3)]
    for s4 in (1.0, -1.0):   # wrist swing (J4 +/-, J6 opposite): reaches the lost wrist direction
        q = q0.copy()
        q[3] += s4 * 1.2
        q[5] -= s4 * 1.2
        seeds.append(q)
    return seeds


def ik_continuation(kin, T0, c, q0, lo, hi, n=10):
    """Track the commanded path in n substeps, warm-starting each IK from the last.
    Returns (fraction of the TAU path reached, q at the last reached substep, pos_err, ori_err)."""
    q = np.clip(np.asarray(q0, float), lo, hi)
    qok, pe, oe = q.copy(), 0.0, 0.0
    for k in range(1, n + 1):
        s = TAU * k / n
        Tt = T0.copy()
        Tt[:3, 3] = T0[:3, 3] + c[:3] * s
        Tt[:3, :3] = rot_exp(c[3:] * s) @ T0[:3, :3]
        q, pe, oe = ik_solve(kin, Tt, q, lo, hi)
        if not (pe < POS_TOL and oe < ORI_TOL):
            return (k - 1) / n, qok, pe, oe
        qok = q.copy()
    return 1.0, qok, pe, oe


def ik_reach(kin, Tt, q0, seeds, lo, hi, stop_dq=0.25, path=None):
    """Nearest (inf-norm) IK solution of Tt within [lo, hi]. path=(T0, c) adds a
    path-continuation solve first (the solution an ideal servo would follow)."""
    best = dict(success=False, pos_err=np.inf, ori_err=np.inf, dq_inf=None, q_star=None, n_success=0,
                frac=None)
    q0 = np.asarray(q0, float)

    def consider(q, pe, oe):
        ok = pe < POS_TOL and oe < ORI_TOL
        if not best['success'] and pe + L * oe < best['pos_err'] + L * best['ori_err']:
            best['pos_err'], best['ori_err'] = pe, oe
        if ok:
            best['n_success'] += 1
            dq = float(np.max(np.abs(q - q0)))
            if best['dq_inf'] is None or dq < best['dq_inf']:
                best.update(success=True, dq_inf=dq, q_star=q, pos_err=pe, ori_err=oe)
            return dq <= stop_dq
        return False

    if path is not None:
        frac, q, pe, oe = ik_continuation(kin, path[0], path[1], q0, lo, hi)
        best['frac'] = frac
        if frac == 1.0 and consider(q, pe, oe):
            return best
    for sd in seeds:
        if consider(*ik_solve(kin, Tt, sd, lo, hi)):
            break
    return best


def near_limit_joints(kin, q, tol=NEAR_LIM):
    out = []
    for i in range(6):
        if q[i] - kin.lower[i] <= tol:
            out.append(f'J{i + 1}lo')
        if kin.upper[i] - q[i] <= tol:
            out.append(f'J{i + 1}hi')
    return out


def oracle(kin, q0, v_w, w_w, seed=0):
    q0 = np.clip(np.asarray(q0, float), kin.lower, kin.upper)
    c = world_to_base(kin, v_w, w_w)
    Jw = WT @ kin.jacobian(q0)
    cw = WT @ c
    vb = kin.vmax * H
    lb = np.maximum(-vb, kin.lower - q0)
    ub = np.minimum(vb, kin.upper - q0)
    p1, o1, dq1 = first_order(Jw, cw, lb, ub)
    p1n, o1n, _ = first_order(Jw, cw, -vb, vb)
    sv = np.linalg.svd(Jw, compute_uv=False)
    T0 = kin.fk(q0)
    Tt = T0.copy()
    Tt[:3, 3] = T0[:3, 3] + c[:3] * TAU
    Tt[:3, :3] = rot_exp(c[3:] * TAU) @ T0[:3, :3]
    rng = np.random.default_rng(seed)
    seeds = make_seeds(q0, rng)
    rl = ik_reach(kin, Tt, q0, seeds, kin.lower, kin.upper, path=(T0, c))
    if rl['success']:   # relaxed only informative here; one cheap solve from q0
        rr = ik_reach(kin, Tt, q0, seeds[:1], kin.lower - RELAX, kin.upper + RELAX)
    else:
        rr = ik_reach(kin, Tt, q0, seeds, kin.lower - RELAX, kin.upper + RELAX, path=(T0, c))
    if rl['success']:
        reach_label = 'RECONFIG_NEAR' if rl['dq_inf'] <= NEAR_DQ else 'RECONFIG_FAR'
    elif rr['success']:
        reach_label = 'BLOCKED_LIMIT'
    else:
        reach_label = 'BLOCKED_WORKSPACE'
    label = 'FEASIBLE_1ST' if p1 >= 0.7 else reach_label
    # strict: first-order feasibility only counts if the 0.3 s target is also reachable nearby
    # (removes singular / at-limit cases where the feasible direction dies within millimetres)
    label_strict = 'FEASIBLE_1ST' if (p1 >= 0.7 and reach_label == 'RECONFIG_NEAR') else reach_label
    past = []
    if rr['success']:
        qs = rr['q_star']
        past = [f'J{i + 1}{"lo" if qs[i] < kin.lower[i] else "hi"}' for i in range(6)
                if qs[i] < kin.lower[i] - 1e-6 or qs[i] > kin.upper[i] + 1e-6]
    sat1 = [f'J{i + 1}' for i in range(6) if (kin.upper[i] - q0[i] < vb[i] - 1e-9 and dq1[i] >= ub[i] - 1e-6)
            or (q0[i] - kin.lower[i] < vb[i] - 1e-9 and dq1[i] <= lb[i] + 1e-6)]

    def rd(x, n=4):
        return None if x is None else round(float(x), n)
    return dict(
        label=label, label_strict=label_strict, progress1=rd(p1), off1=rd(o1), progress1_nolim=rd(p1n), off1_nolim=rd(o1n),
        smin_w=rd(sv[-1], 5), near_limit=near_limit_joints(kin, q0), lim_active_1st=sat1,
        reach_lim=dict(success=rl['success'], pos_err=rd(rl['pos_err'], 6), ori_err=rd(rl['ori_err'], 6),
                       dq_inf=rd(rl['dq_inf']), n_success=rl['n_success'], path_frac=rl['frac'],
                       q_star=None if rl['q_star'] is None else [rd(v) for v in rl['q_star']]),
        reach_rel=dict(success=rr['success'], pos_err=rd(rr['pos_err'], 6), ori_err=rd(rr['ori_err'], 6),
                       dq_inf=rd(rr['dq_inf']), past_limits=past, path_frac=rr['frac'],
                       q_star=None if rr['q_star'] is None else [rd(v) for v in rr['q_star']]),
    )


# ----------------------------------------------------------------------------- sampling
def drive(kin, mod, q0, segs):
    """Replicate the node: each segment = a fresh key press -> reset(q), ramp from zero.
    A zero segment = keys released: hold still."""
    solver = mod.make_solver(kin, DT)
    q = np.asarray(q0, float).copy()
    Rw = kin.R_world_base
    for dur, vw, ww in segs:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        if np.linalg.norm(tgt) < 1e-12:
            continue
        solver.reset(q.copy())
        cmd = np.zeros(6)
        for _ in range(int(round(dur / DT))):
            cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN),
                                  benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
            qn = np.asarray(solver.step(q.copy(), cmd.copy()), float).reshape(6)
            if not np.all(np.isfinite(qn)):
                return q, 'nan'
            q = qn
    return np.clip(q, kin.lower, kin.upper), 'ok'


def _drive_task(args):
    i, q0, seed, total = args
    kin = ArmKin()
    mod = benchrun.load_solver(INTERIM)
    segs = scenarios.random_segs(seed, total, 1.0)
    q, st = drive(kin, mod, q0, segs)
    return i, q.tolist(), st


def wrist_centre_radius(kin, q):
    wc = kin.wrist_center(np.asarray(q, float))
    _, z, p = kin.frames(np.asarray(q, float))
    a, o = z[0], p[0]
    d = wc - o
    return float(np.linalg.norm(d - (d @ a) * a))


def sample_configs(kin, seed=12345, n_uniform=40, n_limit=48, n_sing=32, n_driven=40, workers=2):
    rng = np.random.default_rng(seed)
    lo, hi = kin.lower, kin.upper
    cfgs = []

    def uni():
        return rng.uniform(lo, hi)
    for _ in range(n_uniform):
        cfgs.append(dict(cat='uniform', q0=uni().tolist(), note=''))
    for k in range(n_limit):
        q = uni()
        nj = 1 if rng.random() < 0.6 else 2
        js = rng.choice(6, size=nj, replace=False)
        notes = []
        for j in js:
            side = rng.integers(2)
            exact = rng.random() < 0.4
            off = 0.0 if exact else rng.uniform(0.0, NEAR_LIM)
            q[j] = (lo[j] + off) if side == 0 else (hi[j] - off)
            notes.append(f'J{j + 1}{"lo" if side == 0 else "hi"}{"=" if exact else "~"}')
        cfgs.append(dict(cat='limit', q0=q.tolist(), note=','.join(notes)))
    subs = ['wrist', 'stretch', 'folded', 'shoulder']
    for k in range(n_sing):
        sub = subs[k % 4]
        q = uni()
        if sub == 'wrist':
            q[4] = rng.uniform(-0.05, 0.05) if rng.random() < 0.75 else 0.0
        elif sub == 'stretch':
            q[2] = Q3_STRETCH + rng.uniform(-0.03, 0.03)
        elif sub == 'folded':
            q[2] = rng.uniform(0.0, 0.1)
        else:
            for _ in range(200):
                q = uni()
                q3s = np.linspace(lo[2], hi[2], 350)
                r = [wrist_centre_radius(kin, np.r_[q[:2], t, q[3:]]) for t in q3s]
                kk = int(np.argmin(r))
                if r[kk] < 0.03:
                    # random point within the < 3 cm band around the minimum
                    band = [t for t, rr in zip(q3s, r) if rr < 0.03]
                    q[2] = rng.uniform(min(band), max(band))
                    if wrist_centre_radius(kin, q) < 0.03:
                        break
        cfgs.append(dict(cat='sing_' + sub, q0=np.clip(q, lo, hi).tolist(), note=''))
    tasks = []
    for k in range(n_driven):
        start = [0.0] * 6 if k % 2 == 0 else READY
        tasks.append((len(cfgs) + k, start, 1000 + k, float(rng.uniform(5.0, 20.0))))
    for k, t in enumerate(tasks):
        cfgs.append(dict(cat='driven', q0=None, note=f'start={"zero" if k % 2 == 0 else "ready"} '
                                                     f'seed={t[2]} T={t[3]:.1f}s'))
    res = pmap(_drive_task, tasks, workers)
    for i, q, st in res:
        cfgs[i]['q0'] = q
        if st != 'ok':
            cfgs[i]['note'] += ' (nan during drive)'
    return cfgs


# ----------------------------------------------------------------------------- parallel
def pmap(fn, items, workers):
    workers = max(1, min(int(workers), 2))
    if workers == 1 or len(items) < 2:
        return [fn(x) for x in items]
    from multiprocessing import get_context
    with get_context('fork').Pool(workers) as pool:
        return pool.map(fn, items, chunksize=1)


_KIN = None


def _kin():
    global _KIN
    if _KIN is None:
        _KIN = ArmKin()
    return _KIN


def _oracle_cfg_task(args):
    ci, q0 = args
    kin = _kin()
    out = []
    for k, name in enumerate(CMD_NAMES):
        v, w = command_world(kin, q0, name)
        o = oracle(kin, q0, v, w, seed=ci * 100 + k)
        out.append(dict(cfg=ci, cmd=name, v_world=[round(float(x), 6) for x in v],
                        w_world=[round(float(x), 6) for x in w], **o))
    return out


def cmd_build(a):
    t0 = time.time()
    kin = ArmKin()
    cfgs = sample_configs(kin, seed=a.seed, workers=a.workers)
    print(f'sampled {len(cfgs)} configs in {time.time() - t0:.1f}s', flush=True)
    res = pmap(_oracle_cfg_task, [(i, c['q0']) for i, c in enumerate(cfgs)], a.workers)
    cases = []
    for blk in res:
        for c in blk:
            c['id'] = len(cases)
            c['cat'] = cfgs[c['cfg']]['cat']
            cases.append(c)
    meta = dict(seed=a.seed, H=H, TAU=TAU, NEAR_DQ=NEAR_DQ, RELAX=RELAX, commands=CMD_NAMES,
                built=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(a.cases, 'w') as f:
        json.dump(dict(meta=meta, configs=[dict(i=i, **c) for i, c in enumerate(cfgs)], cases=cases), f)
    print(f'oracle done in {time.time() - t0:.1f}s -> {a.cases}  ({len(cases)} cases)')
    print_label_table(cases, cfgs)


def print_label_table(cases, cfgs):
    cats = sorted({c['cat'] for c in cfgs})
    print(f'{"category":16s} {"n":>5s} ' + ' '.join(f'{lb[:13]:>13s}' for lb in LABELS))
    for cat in cats + ['ALL']:
        sub = [c for c in cases if cat == 'ALL' or c['cat'] == cat]
        print(f'{cat:16s} {len(sub):5d} ' + ' '.join(
            f'{sum(c["label"] == lb for c in sub):6d}/{sum(c["label_strict"] == lb for c in sub):<6d}'
            for lb in LABELS))
    print('(cells: spec label / strict label)')


# ----------------------------------------------------------------------------- runner
_RUN = {}


def _run_init(solver_path, params):
    _RUN['kin'] = ArmKin()
    _RUN['mod'] = benchrun.load_solver(solver_path)
    _RUN['params'] = params


def _run_task(case):
    if 'kin' not in _RUN:
        _run_init(_RUN['path'], _RUN['params_in'])
    kin, mod = _RUN['kin'], _RUN['mod']
    v, w = np.array(case['v_world']), np.array(case['w_world'])
    sc = dict(q0=case['q0'], segs=[(0.3, v, w), (0.7, v, w)])
    t0 = time.time()
    r = benchrun.run_scenario(mod, kin, sc, _RUN['params'])
    return dict(id=case['id'], progress=r['progress'], off=r['off'], p_early=r['segments'][0]['progress'],
                p_late=r['segments'][1]['progress'] if len(r['segments']) > 1 else None,
                q_final=r['q_final'], lim_viol=r['lim_viol'], nan=r['nan'], error=r.get('error'),
                ms_p99=r['ms_p99'], wall=time.time() - t0)


def classify(case, r):
    lab, p = case['label'], r['progress']
    trap = (p < TRAP_P) and lab in ('FEASIBLE_1ST', 'RECONFIG_NEAR')
    slow = lab == 'FEASIBLE_1ST' and TRAP_P <= p < SLOW_P
    ls = case['label_strict']
    pe = r['p_early'] if r['p_early'] is not None else 0.0
    strict = p < TRAP_P and pe < TRAP_P and ls in ('FEASIBLE_1ST', 'RECONFIG_NEAR')
    slow_strict = ls == 'FEASIBLE_1ST' and TRAP_P <= p < SLOW_P
    pf = case['reach_lim'].get('path_frac') or 0.0
    tpath = trap and pe < TRAP_P and pf >= PATH_MIN
    return trap, slow, strict, slow_strict, tpath


def cmd_run(a):
    with open(a.cases) as f:
        db = json.load(f)
    cfgs = db['configs']
    cases = db['cases']
    for c in cases:
        c['q0'] = cfgs[c['cfg']]['q0']
    if a.configs:
        s, e = (int(x) if x else None for x in a.configs.split(':'))
        cases = [c for c in cases if c['cfg'] in range(*slice(s, e).indices(len(cfgs)))]
    if a.cats:
        cases = [c for c in cases if any(c['cat'].startswith(k) for k in a.cats.split(','))]
    params = json.loads(a.params)
    _RUN['path'], _RUN['params_in'] = a.solver, params
    t0 = time.time()
    res = pmap(_run_task, cases, a.workers)
    wall = time.time() - t0
    byid = {r['id']: r for r in res}
    out = []
    for c in cases:
        r = byid[c['id']]
        trap, slow, strict, slow_strict, tpath = classify(c, r)
        out.append(dict(id=c['id'], cfg=c['cfg'], cat=c['cat'], cmd=c['cmd'], label=c['label'],
                        label_strict=c['label_strict'], progress1=c['progress1'],
                        dq_reach=c['reach_lim']['dq_inf'], near_limit=c['near_limit'],
                        path_frac=c['reach_lim'].get('path_frac'),
                        trap=trap, slow=slow, trap_strict=strict, trap_path=tpath, slow_strict=slow_strict, **{k: v for k, v in r.items() if k != 'id'}))
    summ = summarize(out)
    print(f'solver {a.solver}\n{len(out)} cases in {wall:.0f}s')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(dict(solver=a.solver, params=params, cases_file=a.cases, wall_s=wall,
                           summary=summ, results=out), f, indent=0, default=_jdefault)
        print(f'-> {a.out}')
    print_summary(summ, out)


def _jdefault(o):
    if hasattr(o, 'item'):
        return o.item()
    if hasattr(o, 'tolist'):
        return o.tolist()
    return str(o)


def summarize(out):
    s = dict(by_label=_summ(out, 'label'), by_label_strict=_summ(out, 'label_strict'))
    cats = sorted({r['cat'] for r in out})
    s['by_cat'] = {cat: dict(n=sum(r['cat'] == cat for r in out),
                             trap=sum(r['trap'] for r in out if r['cat'] == cat),
                             trap_strict=sum(r['trap_strict'] for r in out if r['cat'] == cat),
                             trap_path=sum(r['trap_path'] for r in out if r['cat'] == cat),
                             slow=sum(r['slow'] for r in out if r['cat'] == cat)) for cat in cats}
    return s


def _summ(out, key):
    s = {}
    for lb in LABELS + ['ALL']:
        sub = [r for r in out if lb == 'ALL' or r[key] == lb]
        if not sub:
            continue
        s[lb] = dict(n=len(sub), mean_progress=round(float(np.mean([r['progress'] for r in sub])), 3),
                     mean_off=round(float(np.mean([r['off'] for r in sub])), 3),
                     stuck=sum(r['progress'] < TRAP_P for r in sub),
                     trap=sum(r['trap'] for r in sub), trap_strict=sum(r['trap_strict'] for r in sub),
                     trap_path=sum(r['trap_path'] for r in sub),
                     slow=sum(r['slow'] for r in sub), slow_strict=sum(r['slow_strict'] for r in sub),
                     nan=sum(bool(r['nan']) for r in sub), lim_viol=sum(r['lim_viol'] > 0 for r in sub))
    return s


def print_summary(s, out):
    for key, title in (('by_label', 'spec label  (TRAP = prog<0.15 & FEASIBLE_1ST|RECONFIG_NEAR)'),
                       ('by_label_strict', 'strict label (FEASIBLE_1ST also needs the 0.3 s target nearby)')):
        print(f'-- {title}')
        print(f'{"label":18s} {"n":>5s} {"prog":>6s} {"off":>6s} {"stuck":>6s} {"TRAP":>5s} {"Tpath":>5s} {"Tstrict":>7s} '
              f'{"SLOW":>5s} {"Sstrict":>7s} {"nan":>4s} {"limv":>4s}')
        for lb in LABELS + ['ALL']:
            if lb not in s[key]:
                continue
            d = s[key][lb]
            print(f'{lb:18s} {d["n"]:5d} {d["mean_progress"]:6.3f} {d["mean_off"]:6.3f} {d["stuck"]:6d} '
                  f'{d["trap"]:5d} {d["trap_path"]:5d} {d["trap_strict"]:7d} {d["slow"]:5d} {d["slow_strict"]:7d} {d["nan"]:4d} '
                  f'{d["lim_viol"]:4d}')
    print('by category (trap/trap_path/trap_strict/slow/n): ' + '  '.join(
        f'{k}={v["trap"]}/{v["trap_path"]}/{v["trap_strict"]}/{v["slow"]}/{v["n"]}' for k, v in s['by_cat'].items()))
    traps = sorted([r for r in out if r['trap']],
                   key=lambda r: (not r['trap_strict'], not r['trap_path'], r['progress']))
    for r in traps[:a_show]:
        print(f'  TRAP{"*" if r["trap_strict"] else ("+" if r["trap_path"] else " ")} id={r["id"]:4d} cfg={r["cfg"]:3d} {r["cat"]:14s} '
              f'{r["cmd"]:8s} {r["label"]:13s}/{r["label_strict"]:13s} p1={r["progress1"]:.2f} dq={r["dq_reach"]} '
              f'pf={r["path_frac"]} prog={r["progress"]:.3f} early={r["p_early"]:.3f} near={",".join(r["near_limit"]) or "-"}')
    if traps:
        print('  (* = trap_strict, + = trap_path only)')


a_show = 25


# ----------------------------------------------------------------------------- validation
def cmd_validate(a):
    kin = ArmKin()
    Rw = kin.R_world_base

    def show(tag, q, v, w, expect=''):
        o = oracle(kin, q, v, w, seed=7)
        rl, rr = o['reach_lim'], o['reach_rel']
        print(f'{tag:34s} {o["label"]:17s} {o["label_strict"]:17s} pf={rl["path_frac"]} p1={o["progress1"]:6.3f} p1nolim={o["progress1_nolim"]:6.3f} '
              f'reach={"Y" if rl["success"] else "n"}(dq={rl["dq_inf"]}) rel={"Y" if rr["success"] else "n"}'
              f'{"(past " + ",".join(rr["past_limits"]) + ")" if rr["past_limits"] else ""} '
              f'near={",".join(o["near_limit"]) or "-"}  {("expect " + expect) if expect else ""}')
        return o

    def axes(q):
        return kin.frames(np.asarray(q, float))[1]

    print('== joint exactly at a limit, commanded further (expect BLOCKED_LIMIT)')
    for j, side in [(5, +1), (5, -1), (0, +1), (3, +1), (4, -1), (1, -1), (2, +1)]:
        q = np.array(READY)
        q[j] = kin.upper[j] if side > 0 else kin.lower[j]
        # twist produced by moving joint j further past its limit (pure single-joint direction)
        Jc = kin.jacobian(q)[:, j] * side
        tw = Jc / np.linalg.norm(WT @ Jc)
        v_w, w_w = Rw @ tw[:3] * V, Rw @ tw[3:] * V  # ~0.15 weighted-m/s
        show(f'J{j + 1}={"hi" if side > 0 else "lo"} push J{j + 1} col', q, v_w, w_w, 'BLOCKED_LIMIT')
    q = np.array(READY)
    q[5] = kin.upper[5]
    for nm in ['+tool_z', '-tool_z']:
        v, w = command_world(kin, q, nm)
        show(f'J6=hi {nm}', q, v, w, 'one of them BLOCKED_LIMIT')

    print('== full stretch, commanded outward (expect BLOCKED_WORKSPACE)')
    for q in ([0.0, -1.2, Q3_STRETCH, 0.0, 0.0, 0.0], [0.4, -1.7, Q3_STRETCH, 0.3, -0.5, 0.2],
              [0.0, -0.6, Q3_STRETCH, 0.0, 0.8, 0.0]):
        q = np.array(q)
        _, z, p = kin.frames(q)
        out_b = kin.fk(q)[:3, 3] - p[1]        # shoulder (J2 origin) -> EE, base frame
        out_w = Rw @ out_b / np.linalg.norm(out_b)
        show(f'stretch q2={q[1]:.1f} outward', q, V * out_w, np.zeros(3), 'BLOCKED_WORKSPACE')
        wc_b = kin.wrist_center(q) - p[1]
        show(f'stretch q2={q[1]:.1f} wc-outward', q, V * Rw @ wc_b / np.linalg.norm(wc_b), np.zeros(3),
             'BLOCKED_WORKSPACE')

    print('== ready pose, all 18 commands (expect FEASIBLE_1ST)')
    for nm in CMD_NAMES:
        v, w = command_world(kin, READY, nm)
        show(f'ready {nm}', READY, v, w)

    print('== J5 = 0, commanded about the lost wrist axis a4 x a5 (expect RECONFIG_NEAR or FEASIBLE_1ST)')
    for q in ([0.0, -1.7, 0.969, 0.0, 0.0, 0.0], [0.0, -1.7, 0.969, 0.8, 0.0, 0.0],
              [0.5, -1.2, 1.6, -0.6, 0.0, 0.3], [0.0, -1.7, 0.969, 0.0, 0.03, 0.0]):
        z = axes(q)
        lost = np.cross(z[3], z[4])
        lost = Rw @ (lost / np.linalg.norm(lost))
        for s in (1, -1):
            show(f'J5=0 q={np.round(q, 2).tolist()} {"+" if s > 0 else "-"}lost'[:34], q, np.zeros(3),
                 s * W * lost)

    print('== q = 0 boot pose, all 18 commands')
    for nm in CMD_NAMES:
        v, w = command_world(kin, np.zeros(6), nm)
        show(f'zero {nm}', np.zeros(6), v, w)


# ----------------------------------------------------------------------------- main
def main():
    global a_show
    if len(sys.argv) > 1 and sys.argv[1] in ('build', 'validate'):
        ap = argparse.ArgumentParser()
        ap.add_argument('mode')
        ap.add_argument('--cases', default=CASES_PATH)
        ap.add_argument('--seed', type=int, default=12345)
        ap.add_argument('--workers', type=int, default=2)
        a = ap.parse_args()
        (cmd_build if a.mode == 'build' else cmd_validate)(a)
        return
    ap = argparse.ArgumentParser(description='Run a servo solver on the trap cases.')
    ap.add_argument('solver')
    ap.add_argument('--out', default='')
    ap.add_argument('--cases', default=CASES_PATH)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--params', default='{}')
    ap.add_argument('--configs', default='', help='config index slice, e.g. 0:40')
    ap.add_argument('--cats', default='', help='comma list of category prefixes, e.g. driven,limit,sing')
    ap.add_argument('--show', type=int, default=25, help='number of traps to list')
    a = ap.parse_args()
    a_show = a.show
    cmd_run(a)


if __name__ == '__main__':
    main()
