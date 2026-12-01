"""Where does drift come from? python3 driftdiag.py solver.py scenario [params]"""
import json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_log
import scenarios, run
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
sc = scenarios.build(kin)[sys.argv[2]]
prm = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
s = mod.make_solver(kin, 0.01, **prm); q = np.array(sc['q0'], float); s.reset(q.copy())
Rw = kin.R_world_base; WT = np.diag([1, 1, 1, .25, .25, .25]); cmd = np.zeros(6)
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww]); d = 0.0; dk = []
    for k in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]), rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
        if np.linalg.norm(WT @ cmd) < 1e-9:
            d += np.linalg.norm(WT @ xa); dk.append((k, np.linalg.norm(WT @ xa)))
        q = qn
    if d > 0.002:
        print(f'seg {si} drift {d:.4f} q={np.round(q,3)} first ticks', [(k, round(v, 4)) for k, v in dk[:6]], 'last', [(k, round(v, 5)) for k, v in dk[-3:]])
