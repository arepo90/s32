"""Adversarial probes for the baseline solvers (verifier-authored).
usage: python3 cands/baselines/verify/probes.py <solver.py> [probe,...]
Own evaluator: counts ALL nonzero commands (no 0.01 threshold), supports dt != 0.01,
reports drift after release separately, per-segment along/off, final q."""
import sys, json
import numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin, rot_exp, rot_log
import run, scenarios
from scenarios import V, W, READY, _segs, random_segs
L = 0.25; WT = np.diag([1, 1, 1, L, L, L])
X, Y, Z = np.eye(3); O = np.zeros(3)
SH = [0.0, -0.74, 1.46616, 0.0, 0.7, 0.0]     # wrist centre exactly on J1 axis (verified, 7e-7 m)

def evaluate(mod, kin, sc, dt=0.01, params={}):
    s = mod.make_solver(kin, dt, **params); q = np.asarray(sc['q0'], float).copy(); s.reset(q.copy())
    Rw = kin.R_world_base; cmd = np.zeros(6); qd_prev = np.zeros(6)
    m = dict(cmd=0, along=0, off=0, drift=0, stuck=0, ticks=0, qd_pk=0, qdd_pk=0, jerky=0, lim=0, nan=False, velv=0)
    segs = []; Q = [q.copy()]
    for si, (dur, vw, ww) in enumerate(sc['segs']):
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww]); sg = dict(cmd=0, along=0, off=0, drift=0)
        for _ in range(int(round(dur / dt))):
            cmd = np.concatenate([run.ramp_dt(cmd[:3], tgt[:3], run.A_LIN, dt), run.ramp_dt(cmd[3:], tgt[3:], run.A_ANG, dt)])
            try:
                qn = np.asarray(s.step(q.copy(), cmd.copy()), float).reshape(6)
            except Exception as e:
                m['nan'] = f'EXC {e}'; break
            if not np.all(np.isfinite(qn)): m['nan'] = True; break
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / dt, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / dt])
            wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
            if nc > 1e-12:
                c = wc / nc; al = wa @ c; of = np.linalg.norm(wa - al * c)
                for d in (m, sg): d['cmd'] += nc * dt; d['along'] += al * dt; d['off'] += of * dt
                m['ticks'] += 1; m['stuck'] += int(al / nc < 0.1)
            else:
                m['drift'] += np.linalg.norm(wa) * dt; sg['drift'] += np.linalg.norm(wa) * dt
            qd = (qn - q) / dt; m['qd_pk'] = max(m['qd_pk'], np.max(np.abs(qd))); m['velv'] += int(np.any(np.abs(qd) > 1.02 * 1.5))
            qdd = np.max(np.abs(qd - qd_prev)) / dt; m['qdd_pk'] = max(m['qdd_pk'], qdd); m['jerky'] += int(qdd > 30); qd_prev = qd
            m['lim'] += int(np.any(qn < kin.lower - 1e-6) or np.any(qn > kin.upper + 1e-6))
            q = qn; Q.append(q.copy())
        segs.append(f"{sg['along']/sg['cmd']:.2f}/{sg['off']/sg['cmd']:.2f}" if sg['cmd'] > 1e-12 else f"drift {sg['drift']:.4f}")
        if m['nan']: break
    c = max(m['cmd'], 1e-12)
    return dict(prog=m['along'] / c, off=m['off'] / c, stuck=m['stuck'] / max(m['ticks'], 1), drift=m['drift'],
                qd_pk=m['qd_pk'], velv=m['velv'], qdd_pk=m['qdd_pk'], jerky=m['jerky'], lim=m['lim'], nan=m['nan'],
                segs=segs, qf=np.round(q, 3).tolist()), np.array(Q)

def ramp_dt(cur, tgt, amax, dt):
    d = tgt - cur; n = np.linalg.norm(d); lim = amax * dt
    return tgt.copy() if n <= lim else cur + d * (lim / n)
run.ramp_dt = ramp_dt

def probes(kin):
    Rw = kin.R_world_base
    ax = lambda q, i: (lambda v: v / np.linalg.norm(v))(Rw @ kin.frames(np.asarray(q, float))[1][i])
    lost = lambda q: (lambda z: (lambda v: v / np.linalg.norm(v))(Rw @ np.cross(z[3], z[4])))(kin.frames(np.asarray(q, float))[1])
    P = {}
    P['long_push_reverse'] = dict(q0=READY, segs=_segs((10, V * X, O), (5, -V * X, O), (2, O, O)))
    P['diag_push_reverse'] = dict(q0=READY, segs=_segs((6, V * (X - Z) / np.sqrt(2), O), (3, -V * (X - Z) / np.sqrt(2), O), (2, O, O)))
    P['boundary_wiggle'] = dict(q0=READY, segs=_segs((3.5, V * X, O), *[(0.3, (1 if i % 2 else -1) * V * X, O) for i in range(10)], (2, O, O)))
    q = [0.0, -1.7, 0.969, 0.0, 0.05, 0.0]; a5 = ax(q, 4)
    P['wrist_feasible_wiggle'] = dict(q0=q, segs=_segs(*[(0.4, O, (1 if i % 2 else -1) * W * a5) for i in range(12)], (1, O, O)))
    a6 = ax(READY, 5)
    P['limit_hold_release'] = dict(q0=READY, segs=_segs((10, O, W * a6), (3, O, O), (1.5, V * Z, O), (3, O, O)))
    P['tiny_boot_2pct'] = dict(q0=[0.0] * 6, segs=_segs((3, 0.02 * V * Z, O), (3, O, 0.02 * W * Y), (1, O, O)))
    P['tiny_ready_2pct'] = dict(q0=READY, segs=_segs((3, 0.02 * V * Y, O), (3, O, 0.02 * W * X), (1, O, O)))
    P['boot_lost_axis'] = dict(q0=[0.0] * 6, segs=_segs((3, O, W * lost([0.0] * 6)), (1, O, O)))
    P['boot_down_then_out'] = dict(q0=[0.0] * 6, segs=_segs((1.5, -V * Z, O), (1.5, -V * X, O), (1.5, V * Y, O), (1, O, O)))
    qs = list(SH); qs[4] = 0.0
    P['shoulder_exact_y'] = dict(q0=SH, segs=_segs((1.5, V * Y, O), (1.5, -V * Y, O), (1, O, O)))
    P['shoulder_wrist_combo'] = dict(q0=qs, segs=_segs((1.5, V * Y, O), (2, O, W * lost(qs)), (1, O, O)))
    qst = list(READY); qst[2] = 2.9727
    P['stretch_exact_in'] = dict(q0=qst, segs=_segs((2, -V * X, O), (1, O, O)))
    P['stretch_exact_out_in'] = dict(q0=qst, segs=_segs((2, V * X, O), (2, -V * X, O), (1, O, O)))
    qe = [0.0, -1.7, 0.969, 0.8, 0.0, 0.0]
    P['lost_exact_stopgo'] = dict(q0=qe, segs=_segs(*[(s, O, W * lost(qe)) if i % 2 == 0 else (s, O, O) for i, s in enumerate([0.4, 0.5] * 5)], (1, O, O)))
    P['lost_dir_reverse'] = dict(q0=[0.0, -1.7, 0.969, 0.0, 0.03, 0.0],
                                 segs=_segs((1.5, O, W * lost([0, -1.7, 0.969, 0, 0.03, 0])), (1.5, O, -W * lost([0, -1.7, 0.969, 0, 0.03, 0])), (1, O, O)))
    P['random_3x'] = dict(q0=READY, segs=random_segs(4242, 30.0, 3.0))
    P['random_boot_long'] = dict(q0=[0.0] * 6, segs=random_segs(555, 40.0, 1.0))
    return P

if __name__ == '__main__':
    kin = ArmKin(); mod = run.load_solver(sys.argv[1]); P = probes(kin)
    names = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] != 'all' else list(P)
    dts = [0.01]
    if '--dt02' in sys.argv: dts = [0.02]
    out = {}
    for n in names:
        for dt in dts:
            r, Q = evaluate(mod, kin, P[n], dt)
            out[n] = r
            print(f"{n:22s} dt={dt} prog={r['prog']:6.3f} off={r['off']:6.3f} stuck={r['stuck']:.3f} drift={r['drift']:.4f} "
                  f"qd_pk={r['qd_pk']:.2f} velv={r['velv']} qdd_pk={r['qdd_pk']:.1f} jerky={r['jerky']} lim={r['lim']} nan={r['nan']}")
            print('     segs: ' + ' | '.join(r['segs']) + f"   qf={r['qf']}")
