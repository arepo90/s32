import sys, time, numpy as np
sys.path.insert(0, 'bench')
import run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver('cands/null_escape/solver.py')
sc = scenarios.build(kin)
T = []
for name in ('wrist_lost_dir_exact', 'boot_zero', 'random_joystick', 'shoulder_pass', 'elbow_stretch'):
    s = sc[name]; sv = mod.make_solver(kin, 0.01); q = np.array(s['q0'], float); sv.reset(q); Rw = kin.R_world_base
    for dur, vw, ww in s['segs']:
        tw = np.r_[Rw.T @ vw, Rw.T @ ww]
        for _ in range(int(dur * 100)):
            t0 = time.perf_counter(); q = sv.step(q, tw); T.append(time.perf_counter() - t0)
            sv.info = {}
T = np.array(T) * 1e3
print(f'n={len(T)} median {np.median(T):.2f} ms  p99 {np.percentile(T,99):.2f} ms  p99.9 {np.percentile(T,99.9):.2f}  max {T.max():.2f}')
