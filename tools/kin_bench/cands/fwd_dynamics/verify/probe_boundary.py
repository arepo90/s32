import sys, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
from scenarios import V, W, READY, _segs
kin = ArmKin()
X,Y,Z = np.eye(3); O=np.zeros(3)
# stretch q3: maximise |wc - p2|
qs = np.linspace(2.9, 3.05, 30001)
d = [np.linalg.norm(kin.wrist_center(np.array([0,-2.3,x,0,0,0])) - kin.frames(np.array([0,-2.3,x,0,0,0]))[2][1]) for x in qs]
print('stretch q3 =', qs[int(np.argmax(d))])
mods = {n: run.load_solver(os.path.join(ROOT, f'cands/fwd_dynamics/{n}.py')) for n in ['solver','solver_pure']}
mods['dls'] = run.load_solver(os.path.join(ROOT, 'bench/solvers/dls_baseline.py'))
for push in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]:
    for dirn, lab in [(X,'x'),(Y,'y'),(-Z,'-z')]:
        sc = dict(q0=READY, segs=_segs((push, V*dirn, O), (2.0, -V*dirn, O), (0.5, O, O)))
        line = f'push {lab} {push:4.1f}s:'
        for n,m in mods.items():
            r = run.run_scenario(m, kin, sc, {})
            s1 = r['segments'][1]
            line += f'  {n}: in={s1["progress"]:.3f}/{s1["off"]:.3f} q3f={r["q_final"][2]:.3f} lim={r["lim_viol"]}'
        print(line)
