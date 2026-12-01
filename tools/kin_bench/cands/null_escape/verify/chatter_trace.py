import sys, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'holdout')
import run, importlib.util
from kin import ArmKin
kin = ArmKin()
spec = importlib.util.spec_from_file_location('h', 'holdout/holdout_scenarios.py'); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
sc = h.build(kin)['chatter_wrist']
for p in ('cands/null_escape/solver.py', 'bench/solvers/dls_baseline.py'):
    m = run.load_solver(p); sv = m.make_solver(kin, 0.01); q = np.array(sc['q0'], float); sv.reset(q)
    Rw = kin.R_world_base; cmd = np.zeros(6); Q = [q.copy()]
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
        for _ in range(int(round(dur / 0.01))):
            d = tgt - cmd; n = np.linalg.norm(d[3:]); cmd = tgt.copy() if n < 0.05 else np.concatenate([tgt[:3], cmd[3:] + d[3:] * 0.05 / n])
            q = np.asarray(sv.step(q.copy(), cmd.copy())); Q.append(q.copy())
    Q = np.array(Q); qd = np.diff(Q, axis=0) / 0.01
    rev = [int(np.sum((np.sign(qd[1:, j]) != np.sign(qd[:-1, j])) & (np.abs(qd[1:, j]) > 0.05) & (np.abs(qd[:-1, j]) > 0.05))) for j in range(6)]
    path = np.sum(np.abs(np.diff(Q, axis=0)), axis=0)
    print(p.split('/')[-1], 'J4 at 0.3s marks', np.round(Q[::30, 3], 2).tolist())
    print('   joint path length (rad)', np.round(path, 2).tolist(), ' velocity reversals >0.05', rev, ' final', np.round(Q[-1], 2).tolist())
