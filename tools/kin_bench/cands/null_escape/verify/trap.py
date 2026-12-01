import sys, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
from scenarios import V, W, _segs
kin = ArmKin(); X, Y, Z = np.eye(3); O = np.zeros(3)
dirs = [('+x', V*X, O), ('-x', -V*X, O), ('+y', V*Y, O), ('-y', -V*Y, O), ('+z', V*Z, O), ('-z', -V*Z, O),
        ('+rx', O, W*X), ('-rx', O, -W*X), ('+ry', O, W*Y), ('-ry', O, -W*Y), ('+rz', O, W*Z), ('-rz', O, -W*Z)]
q0 = [0.0, -0.744, 1.475, 0.0, 0.7, 0.0]
for name, p in [('ne', 'cands/null_escape/solver.py'), ('perm', 'cands/null_escape/solver_permissive.py'), ('dls', 'bench/solvers/dls_baseline.py')]:
    m = run.load_solver(p); out = []
    for dn, v, w in dirs:
        r = run.run_scenario(m, kin, dict(q0=q0, segs=_segs((2.0, V*Y, O), (1.0, v, w))), {})
        s = r['segments'][1]; out.append(f"{dn}:{s['progress']:.2f}/{s['off']:.2f}")
    print(name, 'q_after+y', r['q_final'] if name else '', '\n   ', ' '.join(out), flush=True)
