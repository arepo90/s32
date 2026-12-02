#!/usr/bin/env python3
"""Adversarial hardware-lens tests, merged vs base qp_dik.

    nice -n 19 env OMP_NUM_THREADS=1 python3 hybrid/verify_hardware/adv.py <test> [<test> ...]

tests: steps reversal huge oor lag resync determinism limits elbowtoggle
"""
import sys
import time

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_hardware')
from hwlib import (KIN, MERGED, BASE, DT, V, WR, READY, load, drive, hw_metrics, progress, segs)  # noqa: E402

MODS = {'merged': load(MERGED, 'm_solver'), 'base': load(BASE, 'b_solver')}
X, Y, Z = np.eye(3)
O = np.zeros(3)


def fmt(d):
    return ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in d.items())


def rand_q(rng):
    return rng.uniform(KIN.lower, KIN.upper)


def rand_targets(rng, n, scale=1.0, hold=(0.2, 1.0)):
    out = []
    while len(out) < n:
        d = rng.normal(size=6)
        d /= np.linalg.norm(d)
        tw = np.concatenate([d[:3] * V, d[3:] * WR]) * scale * rng.uniform(0.2, 1.0)
        if rng.random() < 0.15:
            tw = None
        out += [tw] * int(rng.uniform(*hold) / DT)
    return out[:n]


def t_steps():
    """unramped random steps, 20 s, from READY + 12 random poses."""
    rng = np.random.default_rng(1)
    poses = [READY] + [rand_q(rng) for _ in range(12)]
    tg = [rand_targets(np.random.default_rng(100 + i), 2000) for i in range(len(poses))]
    for name, mod in MODS.items():
        agg = dict(vmax=0, vviol=0, amax=0, a_gt25=0, a_gt50=0, lim_exc=0, flips=0)
        worst = None
        for i, q0 in enumerate(poses):
            r = drive(mod, q0, tg[i], ramped=False)
            h = hw_metrics(r['C'])
            for k in ('vviol', 'a_gt25', 'a_gt50'):
                agg[k] += h[k]
            for k in ('vmax', 'amax', 'lim_exc'):
                if h[k] > agg[k]:
                    agg[k] = h[k]
                    if k == 'amax':
                        worst = (i, h['argmax_a'])
            agg['flips'] = max(agg['flips'], h['flips'])
        print(f'steps {name:7s} {fmt(agg)} worst_acc(pose,tick)={worst}')


def t_reversal():
    """bang-bang +/- full stick every 0.1 s (unramped) at several poses."""
    poses = {'ready': READY, 'fine_q5_0.02': np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0]),
             'q5_0': np.array([0.0, -1.7, 0.969, 0.0, 0.0, 0.0]), 'boot0': np.zeros(6),
             'stretch': np.array([0.0, -1.2, 2.9729, 0.0, -0.9, 0.0]),
             'shoulder': np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0]),
             'j6lim': np.array([0.0, -1.7, 0.969, 0.0, -0.9, 1.5708])}
    dirs = {'x': (V * X, O), 'y': (V * Y, O), 'z': (V * Z, O), 'rz': (O, WR * Z), 'rx': (O, WR * X)}
    for name, mod in MODS.items():
        for pn, q0 in poses.items():
            row = []
            for dn, (v, w) in dirs.items():
                tl = []
                for k in range(30):
                    sg = 1 if k % 2 == 0 else -1
                    tl += [np.concatenate([sg * v, sg * w])] * 10
                tl += [None] * 50
                r = drive(mod, q0, tl, ramped=False)
                h = hw_metrics(r['C'])
                row.append(f"{dn}:a{h['amax']:.0f}/v{h['vmax']:.2f}/L{h['lim_exc']:.0e}/f{h['flips']}")
            print(f'rev {name:7s} {pn:13s} ' + ' '.join(row))


def t_huge():
    """huge / non-finite twists, from READY and q5=0."""
    cases = {
        'v49': [np.array([49, 0, 0, 0, 0, 0.])] * 100 + [None] * 60,
        'w49': [np.array([0, 0, 0, 0, 0, 49.])] * 100 + [None] * 60,
        'v1e3': [np.array([1e3, 0, 0, 0, 0, 0.])] * 100 + [None] * 60,
        'mix_1e3_after_motion': [np.array([V, 0, 0, 0, 0, 0.])] * 100 + [np.array([1e3, 0, 0, 0, 0, 0])] * 3
        + [np.array([V, 0, 0, 0, 0, 0.])] * 100 + [None] * 60,
        'inf': [np.array([V, 0, 0, 0, 0, 0.])] * 100 + [np.array([np.inf, 0, 0, 0, 0, 0])] * 5
        + [np.array([V, 0, 0, 0, 0, 0.])] * 100 + [None] * 60,
        'nan_alt': [np.array([V, 0, 0, 0, 0, 0.]) if k % 2 else np.full(6, np.nan) for k in range(300)] + [None] * 60,
        'tiny1e-8': [np.array([1e-8, 0, 0, 0, 0, 0.])] * 100,
        'denorm': [np.array([1e-300, 0, 0, 0, 0, 1e-300])] * 100,
    }
    for name, mod in MODS.items():
        for pn, q0 in (('ready', READY), ('q5_0', np.array([0.0, -1.7, 0.969, 0.0, 0.0, 0.0]))):
            for cn, tl in cases.items():
                try:
                    r = drive(mod, q0, tl, ramped=False, world=False)
                    h = hw_metrics(r['C'])
                    print(f'huge {name:7s} {pn:6s} {cn:22s} {fmt(h)}')
                except Exception as e:  # noqa: BLE001
                    print(f'huge {name:7s} {pn:6s} {cn:22s} EXC {type(e).__name__}: {e}')


def t_oor():
    """q0 outside limits by various amounts on each joint/side; 2 s +z ramped command, then 1 s release."""
    tl = segs([(2.0, V * Z, O), (1.0, None, None)])
    tl0 = segs([(2.0, None, None)])
    for name, mod in MODS.items():
        bad = []
        n = 0
        worst = (0, None)
        for j in range(6):
            for side in (1, -1):
                for amt in (1e-4, 0.01, 0.05, 0.3, 2.0):
                    for cmd, tt in (('cmd', tl), ('idle', tl0)):
                        q0 = READY.copy()
                        q0[j] = (KIN.upper[j] + amt) if side > 0 else (KIN.lower[j] - amt)
                        n += 1
                        try:
                            r = drive(mod, q0, tt)
                        except Exception as e:  # noqa: BLE001
                            bad.append((j, side, amt, cmd, 'EXC ' + str(e)[:40]))
                            continue
                        C = r['C']
                        h = hw_metrics(C)
                        if h.get('nonfinite'):
                            bad.append((j, side, amt, cmd, 'nonfinite'))
                            continue
                        jump = float(np.max(np.abs(np.diff(C, axis=0))))
                        endin = bool(np.all(C[-1] <= KIN.upper + 1e-6) and np.all(C[-1] >= KIN.lower - 1e-6))
                        # monotone recovery: the OOR joint must never move further out
                        out = (C[:, j] - KIN.upper[j]) if side > 0 else (KIN.lower[j] - C[:, j])
                        further = float(np.max(np.diff(out)))
                        if h['amax'] > worst[0]:
                            worst = (h['amax'], (j, side, amt, cmd))
                        if jump > 1.02 * 1.5 * DT or not endin or further > 1e-9 or h['amax'] > 25:
                            bad.append((j + 1, side, amt, cmd, f'jump={jump:.4f} endin={endin} further={further:.2e} amax={h["amax"]:.1f}'))
        print(f'oor {name}: {n} cases, {len(bad)} bad; worst amax {worst}')
        for b in bad[:40]:
            print('   ', b)


def t_lag():
    """motor lag: solver fed the first-order-lagged physical q (tau 30/50/80 ms) on gate-like episodes."""
    eps = {
        'ready_x': (READY, segs([(2.0, V * X, O), (1.0, None, None)])),
        'ready_rz': (READY, segs([(2.0, O, WR * Z), (1.0, None, None)])),
        'fine_ty': (np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0]), segs([(1.5, 0.1 * V * Y, O), (1.0, None, None)])),
        'boot_yaw': (np.zeros(6), segs([(2.0, O, WR * Z), (1.0, None, None)])),
        'j6_hold': (READY, None),
        'push_out_in': (READY, segs([(5.0, V * X, O), (2.0, -V * X, O), (1.0, None, None)])),
        'rand': (READY, rand_targets(np.random.default_rng(7), 2000)),
    }
    a6 = KIN.R_world_base @ KIN.frames(READY)[1][5]
    eps['j6_hold'] = (READY, segs([(10.0, O, WR * a6), (1.0, None, None)]))
    for name, mod in MODS.items():
        for en, (q0, tl) in eps.items():
            row = []
            for tau in (None, 0.03, 0.05, 0.08):
                r = drive(mod, q0, tl, tau=tau)
                hc, hm = hw_metrics(r['C']), hw_metrics(r['M'])
                pr = progress(r['M'], r['T'])
                # command-ahead-of-physical gap
                gap = float(np.max(np.abs(r['C'] - r['M'])))
                row.append(f"tau={tau}:prog={pr if pr is None else round(pr,3)} cA={hc['amax']:.0f} cV={hc['vmax']:.2f} "
                           f"mV={hm['vmax']:.2f} L={max(hc['lim_exc'],hm['lim_exc']):.0e} fl={hc['flips']} gap={gap:.3f}")
            print(f'lag {name:7s} {en:11s} | ' + ' | '.join(row))


def t_resync():
    """measured-q resync after reset with a steady offset (gravity sag / lag residue) and noise.
    Node protocol: push 1 s, release (0.5 s zero twist, hold, reset(q_meas)), push again.
    The command stream must not jump when the solver is re-seeded from q_meas."""
    tl = segs([(1.0, V * X, O), (1.0, None, None), (1.0, V * Y, O), (1.0, None, None)])
    for name, mod in MODS.items():
        for off in (0.0, 0.005, 0.02):
            for noise in (0.0, 2e-4):
                r = drive(mod, READY, tl, tau=0.05, noise=noise, q_offset=np.full(6, off) * np.array([1, -1, 1, 1, -1, 1]),
                          node=True, seed=3)
                hc = hw_metrics(r['C'])
                dC = np.abs(np.diff(r['C'], axis=0)).max(axis=1)
                print(f'resync {name:7s} off={off} noise={noise}: max cmd step={dC.max():.4f} rad '
                      f'(tick {int(dC.argmax())}) cmdV={hc["vmax"]:.2f} cmdA={hc["amax"]:.0f} vviol={hc["vviol"]} flips={hc["flips"]}')


def t_determinism():
    rng = np.random.default_rng(11)
    tl = rand_targets(rng, 1500)
    for name, mod in MODS.items():
        a = drive(mod, READY, tl)['C']
        b = drive(mod, READY, tl)['C']
        # same solver object reused after reset vs fresh
        s = mod.make_solver(KIN, DT)
        s.reset(READY.copy())
        q = READY.copy()
        for k in range(300):
            q = s.step(q, np.array([0.1, 0.05, 0, 0, 0.3, 0.2]))
        s.reset(READY.copy())
        Rw = KIN.R_world_base
        from hwlib import ramp
        cmd = np.zeros(6)
        q = READY.copy()
        Cc = [q.copy()]
        for tg in tl:
            tgt = np.zeros(6) if tg is None else np.concatenate([Rw.T @ tg[:3], Rw.T @ tg[3:]])
            cmd = np.concatenate([ramp(cmd[:3], tgt[:3], 1.5), ramp(cmd[3:], tgt[3:], 5.0)])
            q = s.step(q.copy(), cmd.copy())
            Cc.append(q.copy())
        Cc = np.array(Cc)
        print(f'determinism {name:7s} rerun max|d|={np.max(np.abs(a-b)):.3g}  reused-after-reset max|d|={np.max(np.abs(a-Cc)):.3g}')


def t_limits():
    """q at exact limits (and 1 mrad inside) with a command pushing each joint INTO its limit and
    each joint pushed OUT of it; check snaps (acc > 25), chatter flips, and creep."""
    for name, mod in MODS.items():
        bad = []
        worst = 0.0
        for j in range(6):
            for side in (1, -1):
                for eps in (0.0, 1e-3):
                    q0 = READY.copy()
                    q0[j] = (KIN.upper[j] - eps) if side > 0 else (KIN.lower[j] + eps)
                    T, z, p = KIN.frames(q0)
                    J = KIN.jacobian(q0)
                    for sgn, lab in ((side, 'into'), (-side, 'away')):
                        tw = J[:, j] * sgn
                        tw = tw / max(np.linalg.norm(tw[:3]) / V, np.linalg.norm(tw[3:]) / WR, 1e-9)
                        tl = [tw] * 300 + [None] * 60
                        r = drive(mod, q0, tl, world=False)
                        h = hw_metrics(r['C'])
                        worst = max(worst, h['amax'])
                        if h['amax'] > 25 or h['flips'] > 4 or h['lim_exc'] > 1e-9 or h['vviol']:
                            bad.append(f"J{j+1}{'+' if side>0 else '-'} eps={eps} {lab}: {fmt(h)}")
        print(f'limits {name}: worst acc {worst:.1f}; {len(bad)} flagged')
        for b in bad:
            print('    ', b)


def t_elbowtoggle():
    """elbow_cross: band applies only while the wrist-centre demand is radially outward. Drive J3 toward
    q3* with an inward/tangential command, then flip the stick to outward. With the band switched on
    mid-approach, J3's rate bound drops to _vlim(d, a_elb) at once."""
    # start folded-ish, command that increases q3 toward stretch: radial outward would be blocked;
    # use a tangential command whose motion still increases q3, then add outward.
    q0 = np.array([0.0, -1.2, 2.55, 0.0, -0.9, 0.0])
    s = MODS['merged'].make_solver(KIN, DT)
    T, z, p = KIN.frames(q0)
    J = KIN.jacobian(q0)
    tw3 = J[:, 2] / np.linalg.norm(J[:3, 2]) * V   # direction J3 alone makes (mostly tangential at the elbow?)
    for name, mod in MODS.items():
        for lead in (0.0, 0.3, 0.6):
            # pure J3-column command, then the same with an outward component (radial from J2 to wc)
            T, z, pj = KIN.frames(q0)
            rad = pj[4] - pj[1]
            rad -= (rad @ z[1]) * z[1]
            rad /= np.linalg.norm(rad)
            out = tw3.copy()
            out[:3] = tw3[:3] + lead * V * rad
            out[:3] *= V / np.linalg.norm(out[:3])
            res = []
            for sw in (40, 60, 80, 100):
                tl = [tw3] * sw + [out] * 100 + [None] * 60
                r = drive(mod, q0, tl, world=False, ramped=False)
                h = hw_metrics(r['C'][sw - 5:])
                q3 = r['C'][:, 2]
                res.append(f"sw{sw}:a{h['amax']:.0f}/q3max{q3.max():.3f}/f{h['flips']}")
            print(f'elbow {name:7s} lead={lead} ' + ' '.join(res))


def t_noise():
    """pinned at a limit with lagged + noisy measured q (encoder noise can read past the limit):
    the out-of-range guard then ramps the joint back in -> does it chatter at the bound?"""
    a6 = KIN.R_world_base @ KIN.frames(READY)[1][5]
    eps = {'j6_hold': (READY, segs([(6.0, O, WR * a6), (1.0, None, None)])),
           'j6_hold_rev': (READY, segs([(6.0, O, -WR * a6), (1.0, None, None)]))}
    for name, mod in MODS.items():
        for en, (q0, tl) in eps.items():
            for tau, noise in ((None, 0.0), (0.05, 0.0), (0.05, 1e-4), (0.05, 5e-4), (None, 5e-4)):
                if tau is None and noise:
                    # open loop but the node resyncs from a noisy encoder every tick (worst case)
                    r = drive(mod, q0, tl, tau=1e-9, noise=noise, seed=2)
                else:
                    r = drive(mod, q0, tl, tau=tau, noise=noise, seed=2)
                hc = hw_metrics(r['C'][100:])
                j6 = r['C'][:, 5]
                hit = next((k for k in range(len(j6)) if abs(j6[k]) > KIN.upper[5] - 0.01), None)
                creep = float(np.linalg.norm(KIN.fk(r['M'][-1])[:3, 3] - KIN.fk(r['M'][hit])[:3, 3])) if hit else 0.0
                # J6 command flips while pinned
                d6 = np.diff(j6[hit:]) if hit else np.zeros(1)
                sg = np.sign(np.where(np.abs(d6) > 1e-4, d6, 0))
                nz = sg[sg != 0]
                fl6 = int(np.sum(nz[1:] != nz[:-1]))
                print(f'noise {name:7s} {en:11s} tau={tau} n={noise}: cmdA={hc["amax"]:.0f} a>25={hc["a_gt25"]} '
                      f'flips={hc["flips"]} j6flips(>1e-4)={fl6} creep={creep:.4f} lim={hc["lim_exc"]:.1e}')


def t_nearstretch():
    """random stick (ramped, like the node, or unramped) from poses with q3 near q3*, near J5=0, and in
    the boot corner; per-joint accel spikes in the command stream (> 25 rad/s^2 exceeds the 20 box)."""
    rng = np.random.default_rng(21)
    fams = {}
    fams['stretch'] = [np.array([rng.uniform(-1, 1), rng.uniform(-2.2, -0.6), rng.uniform(2.75, 3.2),
                                 rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)]) for _ in range(16)]
    fams['wrist0'] = [np.array([rng.uniform(-1, 1), rng.uniform(-2.2, -0.6), rng.uniform(0.5, 2.5),
                                rng.uniform(-1.4, 1.4), rng.uniform(-0.03, 0.03), rng.uniform(-1.4, 1.4)]) for _ in range(16)]
    fams['corner'] = [np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0), rng.uniform(0, 0.2),
                                rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.1), rng.uniform(-0.3, 0.3)]) for _ in range(16)]
    for ramped in (True, False):
        for name, mod in MODS.items():
            for fn, poses in fams.items():
                per = np.zeros(6, int)
                worst = (0.0, None)
                nspk = 0
                vv = 0
                for i, q0 in enumerate(poses):
                    tl = rand_targets(np.random.default_rng(300 + i), 1500, hold=(0.1, 0.8))
                    r = drive(mod, q0, tl, ramped=ramped)
                    C = r['C']
                    qd = np.diff(C, axis=0) / DT
                    qdd = np.abs(np.diff(qd, axis=0)) / DT
                    sp = qdd > 25.0
                    per += sp.sum(axis=0)
                    nspk += int(np.any(sp, axis=1).sum())
                    vv += int(np.sum(np.any(np.abs(qd) > 1.5, axis=1)))
                    if qdd.max() > worst[0]:
                        k, j = np.unravel_index(np.argmax(qdd), qdd.shape)
                        worst = (float(qdd.max()), (i, int(k), int(j) + 1))
                print(f"near {'ramp' if ramped else 'step'} {name:7s} {fn:8s} ticks_a>25={nspk} per_joint={per.tolist()} "
                      f"vviol={vv} worst={worst[0]:.0f} (pose,tick,joint)={worst[1]}", flush=True)


TESTS = dict(nearstretch=t_nearstretch, noise=t_noise, steps=t_steps, reversal=t_reversal, huge=t_huge, oor=t_oor, lag=t_lag, resync=t_resync,
             determinism=t_determinism, limits=t_limits, elbowtoggle=t_elbowtoggle)

if __name__ == '__main__':
    for t in sys.argv[1:]:
        t0 = time.time()
        TESTS[t]()
        print(f'[{t} {time.time()-t0:.0f}s]', flush=True)
