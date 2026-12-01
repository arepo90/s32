"""Release-drift replay of worst sweep77 episode + abrupt (unramped) stick steps."""
import sys, json
import numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'cands/baselines/verify')
from kin import ArmKin, rot_log
import run, scenarios
from probes import evaluate, V, W, READY, _segs, X, Y, Z, O, WT
kin = ArmKin(); path = sys.argv[1]; stem = path.split('/')[-1][:-3]; mod = run.load_solver(path)
eps = json.load(open(f'cands/baselines/verify/sweep77_{stem}.json'))['episodes']
i = int(np.argmax([e['drift'] for e in eps])); e = eps[i]
print('worst-drift episode', i, 'drift', round(e['drift'], 4), 'off', round(e['off'], 3))
rng = np.random.default_rng(77)
for k in range(i + 1): q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
segs = scenarios.random_segs(10_000 + 77 * 1000 + i, 4.0, 1.0) + [(10.0, O, O)]
r, Q = evaluate(mod, kin, dict(q0=q0, segs=segs))
print('replay + 10 s release: segs', r['segs'][-3:], 'drift total', round(r['drift'], 4))
n = len(Q); tail = Q[-1000:]
print('joint motion in last 10 s (rad):', np.round(tail[-1] - tail[0], 3), ' in final 5 s:', np.round(tail[-1] - tail[-500], 4))
# abrupt step start/stop (no ramp)
s = mod.make_solver(kin, 0.01); q = np.array(READY, float); s.reset(q.copy()); qdp = np.zeros(6); pk = 0; Rw = kin.R_world_base
tw = np.r_[Rw.T @ (V * X), 0, 0, 0]
for t in range(200):
    c = tw if t < 100 else np.zeros(6)
    qn = np.asarray(s.step(q.copy(), c.copy()), float); qd = (qn - q) / 0.01; qdd = np.max(np.abs(qd - qdp)) / 0.01
    if t in (0, 1, 99, 100, 101): print(f'  step t={t} cmd={"on " if t < 100 else "off"} |qd|max={np.max(np.abs(qd)):.3f} qdd={qdd:.1f}')
    qdp = qd; q = qn
