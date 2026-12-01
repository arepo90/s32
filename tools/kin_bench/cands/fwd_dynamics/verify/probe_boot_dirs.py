import sys, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
from scenarios import V, W, _segs
kin = ArmKin(); X,Y,Z=np.eye(3); O=np.zeros(3)
mods = {'solver': run.load_solver(os.path.join(ROOT,'cands/fwd_dynamics/solver.py')),
        'pure': run.load_solver(os.path.join(ROOT,'cands/fwd_dynamics/solver_pure.py')),
        'dls': run.load_solver(os.path.join(ROOT,'bench/solvers/dls_baseline.py'))}
q_folded = [0.4, -0.05, 0.0, 0.3, 0.6, -0.3]   # folded corner like random_holdout_boot seg 6-16
for qn, q0 in [('ZERO', [0.0]*6), ('folded', q_folded)]:
    for lab, v, w in [('+x',V*X,O),('-x',-V*X,O),('+y',V*Y,O),('-y',-V*Y,O),('+z',V*Z,O),('-z',-V*Z,O),('wx',O,W*X),('wy',O,W*Y),('wz',O,W*Z),('-wy',O,-W*Y)]:
        sc = dict(q0=q0, segs=_segs((1.5, v, w), (0.3, O, O)))
        line = f'{qn:6s} {lab:4s}'
        for n, m in mods.items():
            r = run.run_scenario(m, kin, sc, {})
            line += f' | {n}: {r["segments"][0]["progress"]:.2f}/{r["segments"][0]["off"]:.2f} qdpk {r["qd_pk"]:.2f}'
        print(line)
