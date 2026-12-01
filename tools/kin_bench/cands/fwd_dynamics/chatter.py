"""Velocity-reversal ('chatter') count over the sweep: a joint whose velocity flips sign with |qd|>0.3 rad/s
on both sides within 0.3 s. python3 chatter.py solver.py '[{params},...]' [N]"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import scenarios, run
kin = ArmKin(); cfgs = json.loads(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 150
rng = np.random.default_rng(5); SW = []
for i in range(N):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    SW.append(dict(q0=q0, segs=scenarios.random_segs(10_000 + 5000 + i, 4.0, 1.0)))
SC = scenarios.build(kin)
def job(a):
    ci, key = a
    sc = SW[key] if isinstance(key, int) else SC[key]
    s = run.load_solver(sys.argv[1]).make_solver(kin, 0.01, **cfgs[ci])
    q = np.array(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6); Rw = kin.R_world_base
    QD = []
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / 0.01))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float); QD.append((qn - q) / 0.01); q = qn
    QD = np.array(QD); n = 0
    for j in range(6):
        v = QD[:, j]; last = None
        for t in range(len(v)):
            if abs(v[t]) > 0.3:
                sg = np.sign(v[t])
                if last is not None and sg != last[0] and t - last[1] <= 30:
                    n += 1
                last = (sg, t)
    return ci, key, n
keys = list(range(N)) + list(SC)
with Pool(16) as p: out = p.map(job, [(ci, k) for ci in range(len(cfgs)) for k in keys])
for ci, c in enumerate(cfgs):
    sw = sum(n for i, k, n in out if i == ci and isinstance(k, int))
    eps = sum(1 for i, k, n in out if i == ci and isinstance(k, int) and n > 0)
    sc = {k: n for i, k, n in out if i == ci and not isinstance(k, int) and n > 0}
    print(json.dumps(c), 'sweep reversals', sw, 'episodes', eps, 'scenarios', sc)
top = sorted([(n, k) for i, k, n in out if i == 0 and isinstance(k, int)], reverse=True)[:8]
print('top episodes cfg0', top)
