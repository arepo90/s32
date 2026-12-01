"""Diagnostic: run one scenario, print per-tick solver internals around low-progress ticks."""
import sys, os, json, importlib.util
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_log
import scenarios, run
kin = ArmKin()
name = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), 'solver.py')
params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
every = int(sys.argv[4]) if len(sys.argv) > 4 else 10
mod = run.load_solver(path)
if name.startswith('sweep:'):
    i = int(name[6:]); rng = np.random.default_rng(5)
    for j in range(i + 1):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
else:
    sc = scenarios.build(kin)[name]
sol = mod.make_solver(kin, 0.01, **params)
q = np.array(sc['q0'], float); sol.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); WT = np.diag([1, 1, 1, .25, .25, .25])
tick = 0
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for _ in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
        qn = sol.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
        pr = wa @ wc / nc**2 if nc > 1e-9 else np.nan
        sm = np.linalg.svd(WT @ kin.jacobian(qn), compute_uv=False)[-1]
        if tick % every == 0 or (nc > 0.01 and pr < 0.1 and tick % 2 == 0 and every < 1000):
            L = getattr(sol, 'last', {})
            print(f'{tick:4d} s{si} pr={pr:6.3f} smin={sm:.3f} q=' + ' '.join(f'{v:6.3f}' for v in qn) +
                  ' qd=' + ' '.join(f'{v:5.2f}' for v in (qn - q) / .01) + ' ' + ' '.join(f'{k}={v:.3g}' for k, v in L.items() if np.isscalar(v)))
        q = qn; tick += 1
    print('seg', si, 'cmd world v', vw, 'w', ww)
