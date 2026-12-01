"""Per-tick trace of one scenario: python3 cands/decoupled_wrist/diag.py <scenario> [every] [params-json] [solverfile]"""
import sys, os, json
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(R, 'bench'))
from kin import ArmKin, rot_log
import scenarios, run
name = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
sf = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(__file__), 'solver.py')
mod = run.load_solver(sf)
kin = ArmKin()
if name.startswith('sweep:'):
    _i = int(name.split(':')[1]); _rng = np.random.default_rng(5)
    for _k in range(_i + 1):
        _q0 = _rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    sc = dict(q0=_q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + _i, 4.0, 1.0))
else:
    sc = scenarios.build(kin)[name]
s = mod.make_solver(kin, 0.01, **params)
q = np.array(sc['q0'], float); s.reset(q)
Rw = kin.R_world_base; cmd = np.zeros(6); t = 0
WT = np.diag([1, 1, 1, .25, .25, .25])
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for k in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
        al = wa @ wc / nc if nc > 1e-9 else 0; of = np.linalg.norm(wa - al * wc / nc) if nc > 1e-9 else np.linalg.norm(wa)
        if t % every == 0:
            d = s.dbg
            print(f'{t:4d} s{si} q={qn} qd={(qn-q)/.01} al={al/max(nc,1e-9):.2f} of={of/max(nc,1e-9):.2f} ov={d.get("override")} g={d.get("gate",1):.2f} mu={d.get("mu",-1):.2f} cos={d.get("cos",-1):.2f} lk={d.get("ia",{}).get("locked")}{d.get("iw",{}).get("locked")} sm={d.get("iw",{}).get("smin",0):.3f}')
        q = qn; t += 1
