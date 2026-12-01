import sys, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'holdout')
import run
from kin import ArmKin
import holdout_scenarios as H
kin = ArmKin()
for sol in ('cands/qp_dik/solver.py', 'bench/solvers/dls_baseline.py'):
    mod = run.load_solver(sol)
    for name in ('chatter_wrist', 'slow_fine'):
        sc = H.build(kin)[name]
        s = mod.make_solver(kin, 0.01); q = np.array(sc['q0'], float); s.reset(q.copy())
        Rw = kin.R_world_base; cmd = np.zeros(6); Q = [q.copy()]
        for dur, vw, ww in sc['segs']:
            tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
            for _ in range(int(round(dur / 0.01))):
                cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
                q = np.asarray(s.step(q.copy(), cmd.copy()), float); Q.append(q.copy())
        Q = np.array(Q); dQ = np.diff(Q, axis=0)
        path = np.abs(dQ).sum(0)
        rev = [(np.diff(np.sign(dQ[:, j][np.abs(dQ[:, j]) > 1e-5])) != 0).sum() for j in range(6)]
        print(sol.split('/')[-1], name, 'joint path (rad)', np.round(path, 2), 'reversals', rev,
              'J4 range', np.round([Q[:, 3].min(), Q[:, 3].max()], 2))
