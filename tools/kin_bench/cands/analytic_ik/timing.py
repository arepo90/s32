"""Single-process step-time distribution over visible scenarios + first N sweep episodes."""
import sys, time; sys.path.insert(0, 'bench')
import numpy as np, run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
scs = list(scenarios.build(kin).values())
rng = np.random.default_rng(5)
for i in range(N):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    scs.append(dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)))
T = []
for sc in scs:
    s = mod.make_solver(kin, 0.01); q = np.array(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6)
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
        for _ in range(int(round(dur / 0.01))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
            t0 = time.perf_counter(); q = s.step(q.copy(), cmd.copy()); T.append(time.perf_counter() - t0)
T = 1e3 * np.array(T)
print(f'ticks {len(T)}  median {np.median(T):.3f} ms  p90 {np.percentile(T,90):.3f}  p99 {np.percentile(T,99):.3f}  p99.9 {np.percentile(T,99.9):.3f}  max {T.max():.3f} ms')
