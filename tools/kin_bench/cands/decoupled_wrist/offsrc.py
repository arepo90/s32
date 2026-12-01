"""Attribute along/off/stuck of sweep episodes to solver regimes (lock-LS, override, gate<1, mu)."""
import sys, os, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'bench')
from kin import ArmKin, rot_log
import scenarios, run
N = int(sys.argv[1]); P = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
WT = np.diag([1, 1, 1, .25, .25, .25])
def job(i):
    kin = ArmKin(); mod = run.load_solver('cands/decoupled_wrist/solver.py'); rng = np.random.default_rng(5)
    for _ in range(i + 1):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    segs = scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)
    s = mod.make_solver(kin, 0.01, **P); q = q0.copy(); s.reset(q); cmd = np.zeros(6); Rw = kin.R_world_base
    acc = {}
    for dur, vw, ww in segs:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for k in range(int(round(dur / 0.01))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = s.step(q.copy(), cmd.copy())
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
            wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
            if nc > 0.01:
                al = wa @ wc / nc; of = np.linalg.norm(wa - al * wc / nc)
                d = s.dbg
                lk = bool(np.any(d['ia']['locked']) or np.any(d['iw']['locked'])) if 'ia' in d else False
                cat = ('LOCK' if lk else 'free') + ('/OV' if d.get('override') else '')
                a = acc.setdefault(cat, np.zeros(4)); a += [nc * .01, al * .01, of * .01, al / nc < 0.1]
            q = qn
    return acc
with Pool(14) as p:
    tot = {}
    for acc in p.map(job, range(N)):
        for k, v in acc.items():
            tot.setdefault(k, np.zeros(4)); tot[k] += v
C = sum(v[0] for v in tot.values())
for k, v in sorted(tot.items(), key=lambda kv: -kv[1][0]):
    print(f'{k:16s} cmd_share={v[0]/C:.3f} prog={v[1]/v[0]:.3f} off={v[2]/v[0]:.3f} stuck_ticks={int(v[3])}  contrib_off={v[2]/C:.3f} lost_prog={(v[0]-v[1])/C:.3f}')
