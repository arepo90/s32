"""Per-segment summary: python3 cands/decoupled_wrist/segdiag.py <scenario> [params-json] [solverfile]
prints, per segment, the command (world), progress/off, q at start/end, min sigma's, gate, locks."""
import sys, os, json
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(R, 'bench'))
from kin import ArmKin, rot_log
import scenarios, run
name = sys.argv[1]
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
sf = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), 'solver.py')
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
Rw = kin.R_world_base; cmd = np.zeros(6)
WT = np.diag([1, 1, 1, .25, .25, .25])
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    A = C = O = 0.0; q0 = q.copy(); gmin = 1; locks = set(); ovs = 0; stuck = 0
    for k in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
        if nc > 0.01:
            al = wa @ wc / nc; A += al; C += nc; O += np.linalg.norm(wa - al * wc / nc); stuck += al / nc < 0.1
        d = s.dbg; gmin = min(gmin, d.get('gate', 1))
        for nm, key in (('a', 'ia'), ('w', 'iw')):
            if key in d:
                for j in np.flatnonzero(d[key]['locked']):
                    locks.add(f'{nm}{j}')
        ovs += bool(d.get('override'))
        q = qn
    print(f'seg{si:2d} v={vw} w={ww} prog={A/max(C,1e-9):.2f} off={O/max(C,1e-9):.2f} stuck={stuck} gmin={gmin:.2f} ov={ovs} locks={sorted(locks)}\n      q0={q0} q1={q}')
