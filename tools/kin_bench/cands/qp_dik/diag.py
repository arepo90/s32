"""Per-tick diagnostics: python3 cands/qp_dik/diag.py solver.py scenario [seg_lo seg_hi] [--params json] [--every k]"""
import sys, os, json, argparse
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run, scenarios
from kin import ArmKin, rot_log
ap = argparse.ArgumentParser()
ap.add_argument('solver'); ap.add_argument('scen')
ap.add_argument('--segs', default='')
ap.add_argument('--params', default='{}')
ap.add_argument('--every', type=int, default=10)
a = ap.parse_args()
kin = ArmKin(); mod = run.load_solver(a.solver)
if a.scen.startswith('sweep:'):
    i = int(a.scen.split(':')[1]); rng = np.random.default_rng(5)
    q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(i + 1)]
    sc = dict(q0=q0s[i], segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
else:
    sc = scenarios.build(kin)[a.scen]
segs = [int(x) for x in a.segs.split(',')] if a.segs else None
sol = mod.make_solver(kin, run.DT, **json.loads(a.params))
q = np.asarray(sc['q0'], float); sol.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); WT = run.WT
np.set_printoptions(precision=3, suppress=True, linewidth=250)
k = 0
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    show = segs is None or (segs[0] <= si <= segs[-1])
    if show: print(f'--- seg {si} dur {dur} tgt {tgt}')
    for t in range(int(round(dur / run.DT))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
        qn = np.asarray(sol.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / run.DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / run.DT])
        wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
        al = wa @ wc / nc if nc > 1e-9 else 0; of = np.linalg.norm(wa - al * wc / nc) if nc > 1e-9 else np.linalg.norm(wa)
        if show and t % a.every == 0:
            info = getattr(sol, 'info', {})
            ss = ' '.join(f'{kk}={v:.3f}' if isinstance(v, float) else f'{kk}={v}' for kk, v in info.items())
            print(f'{k:5d} q={qn} qd={(qn-q)/run.DT} pr={al/max(nc,1e-9):.2f} of={of/max(nc,1e-9):.2f} {ss}')
        q = qn; k += 1
