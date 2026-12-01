"""Fraction of commanded ticks spent in each MoveIt-like status per scenario (+ status at the first halt)."""
import sys, collections, numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin
import run, scenarios
kin = ArmKin(); mod = run.load_solver('cands/baselines/moveit_like.py')
for name, sc in scenarios.build(kin).items():
    s = mod.make_solver(kin, run.DT); q = np.asarray(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6)
    cnt = collections.Counter(); n = 0
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
        for _ in range(int(round(dur / run.DT))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
            q = s.step(q.copy(), cmd.copy())
            if np.any(cmd): cnt[s.status] += 1; n += 1
    print(f'{name:22s} ' + ' '.join(f'{k}={v / n:.2f}' for k, v in cnt.most_common()))
