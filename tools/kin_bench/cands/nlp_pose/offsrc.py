"""Attribute 'off' and missing progress in sweep episodes to solver states."""
import sys, os, json
import numpy as np
from multiprocessing import Pool
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import warnings; warnings.filterwarnings('ignore')
from kin import ArmKin, rot_log
import run, scenarios
WT = np.diag([1, 1, 1, .25, .25, .25])

def ep(args):
    path, params, i, q0 = args
    kin = ArmKin(); mod = run.load_solver(path)
    segs = scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)
    sol = mod.make_solver(kin, 0.01, **params); q = np.array(q0); sol.reset(q.copy())
    cmd = np.zeros(6); Rw = kin.R_world_base; acc = {}
    for dur, vw, ww in segs:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / 0.01))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
            qn = sol.step(q.copy(), cmd.copy())
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
            wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
            if nc > 0.01:
                ch = wc / nc; al = wa @ ch; of = np.linalg.norm(wa - al * ch)
                L = sol.last
                ramping = not np.allclose(cmd, tgt)
                atlim = np.any((qn <= kin.lower + 1e-3) | (qn >= kin.upper - 1e-3))
                key = ('ramp' if ramping else 'steady') + ('/lim' if atlim else '') + ('/fpos<1' if L.get('fpos', 1) < 0.99 else '') + ('/att' if L.get('att', 0) else '')
                a = acc.setdefault(key, np.zeros(4)); a += [nc * .01, al * .01, of * .01, 1]
            q = qn
    return acc

if __name__ == '__main__':
    path = sys.argv[1]; params = json.loads(sys.argv[2]); n = int(sys.argv[3])
    kin = ArmKin(); rng = np.random.default_rng(5)
    jobs = [(path, params, i, rng.uniform(kin.lower + 0.05, kin.upper - 0.05)) for i in range(n)]
    with Pool(15) as p:
        out = p.map(ep, jobs, chunksize=1)
    tot = {}
    for a in out:
        for k, v in a.items():
            tot[k] = tot.get(k, 0) + v
    C = sum(v[0] for v in tot.values())
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1][2]):
        print(f'{k:28s} ticks={int(v[3]):6d} cmd_share={v[0]/C:.3f} along/cmd={v[1]/v[0]:.3f} off/cmd={v[2]/v[0]:.3f}  off_share_of_total={v[2]/C:.4f} missing_share={(v[0]-v[1])/C:.4f}')
