import sys, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
from scenarios import V, W, _segs
kin = ArmKin(); X, Y, Z = np.eye(3); O = np.zeros(3)
z = kin.frames(np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0]))[1]
lost = kin.R_world_base @ np.cross(z[3], z[4]); lost /= np.linalg.norm(lost)
print('lost axis (world)', np.round(lost, 3), ' |.Z|', abs(lost @ Z).round(3), ' |.X|', abs(lost @ X).round(3))
for name, p in [('ne', 'cands/null_escape/solver.py'), ('dls', 'bench/solvers/dls_baseline.py')]:
    m = run.load_solver(p)
    for k in (1.0, 0.5, 0.3, 0.2, 0.1):
        out = []
        for ax in (Z, X):
            r = run.run_scenario(m, kin, dict(q0=[0.0, -1.7, 0.969, 0.0, 0.02, 0.0], segs=_segs((1.5, O, k * W * ax), (0.2, O, O))), {})
            s = r['segments'][0]; out.append(f"{'rz' if ax is Z else 'rx'} {s['progress']:.2f}/{s['off']:.2f} stuck {r['stuck']:.2f} qdpk {r['qd_pk']:.2f}")
        print(name, f'stick {k:4.2f}:', ' | '.join(out), flush=True)
