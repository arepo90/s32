import sys, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
from scenarios import V, W, _segs
kin = ArmKin(); Rw = kin.R_world_base
mods = {n: run.load_solver(p) for n, p in [('ne', 'cands/null_escape/solver.py'), ('perm', 'cands/null_escape/solver_permissive.py'), ('dls', 'bench/solvers/dls_baseline.py')]}
def axdist(q2, q3):
    qq = np.array([0, q2, q3, 0, 0.3, 0.]); fr = kin.frames(qq); z1 = fr[1][0]; p1 = fr[2][0]
    r = kin.wrist_center(qq) - p1; return np.linalg.norm(r - (r @ z1) * z1)
X, Y, Z = np.eye(3); O = np.zeros(3)
rows = []
for q3 in (0.05, 0.66, 1.475, 2.29):
    q2 = min(np.linspace(-3.14, 0, 3000), key=lambda a: axdist(a, q3))
    for q5 in (0.0, 0.3, 0.7):
        q0 = [0.0, float(q2), q3, 0.0, q5, 0.0]
        for nm, v in (('+y', V*Y), ('-x', -V*X), ('+z', V*Z)):
            r = {k: run.run_scenario(m, kin, dict(q0=q0, segs=_segs((2.0, v, O), (2.0, V*X, O), (0.3, O, O))), {}) for k, m in mods.items()}
            print(f'q3={q3:5.2f} q2={q2:6.3f} q5={q5:.1f} {nm}: ' + ' | '.join(
                f"{k} seg0 {r[k]['segments'][0]['progress']:.2f}/{r[k]['segments'][0]['off']:.2f} then+x {r[k]['segments'][1]['progress']:.2f}/{r[k]['segments'][1]['off']:.2f} stuck {r[k]['stuck']:.2f}" for k in r), flush=True)
