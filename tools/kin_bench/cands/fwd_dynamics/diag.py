"""Per-segment diagnostics: python3 diag.py solver.py scenario [--params json] [--seg a,b] [--ticks]"""
import argparse, json, os, sys, importlib.util
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_exp, rot_log
import scenarios, run

ap = argparse.ArgumentParser()
ap.add_argument('solver'); ap.add_argument('scenario')
ap.add_argument('--params', default='{}'); ap.add_argument('--seg', default='')
ap.add_argument('--ticks', action='store_true'); ap.add_argument('--every', type=int, default=5)
ap.add_argument('--sweep', type=int, default=-1)
a = ap.parse_args()
kin = ArmKin(); mod = run.load_solver(a.solver)
if a.sweep >= 0:
    rng = np.random.default_rng(5)
    for i in range(a.sweep + 1):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + a.sweep, 4.0, 1.0))
else:
    sc = scenarios.build(kin)[a.scenario]
solver = mod.make_solver(kin, 0.01, **json.loads(a.params))
q = np.asarray(sc['q0'], float).copy(); solver.reset(q.copy())
Rw = kin.R_world_base; WT = np.diag([1, 1, 1, .25, .25, .25]); cmd = np.zeros(6)
segs = [int(s) for s in a.seg.split(',')] if a.seg else None
qd_prev = np.zeros(6)
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww]); S = np.zeros(4); n = 0
    show = segs is None or si in segs
    if show: print(f'--- seg {si} dur {dur} v_world {np.round(vw,3)} w_world {np.round(ww,3)}  q={np.round(q,3)}')
    for k in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(solver.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
        wa, wc = WT @ xa, WT @ cmd; nc = np.linalg.norm(wc)
        al = of = 0.0
        if nc > 0.01:
            c = wc / nc; al = wa @ c; of = np.linalg.norm(wa - al * c)
        qd = (qn - q) / .01; qdd = np.max(np.abs(qd - qd_prev)) / .01; qd_prev = qd
        sm = np.linalg.svd(WT @ kin.jacobian(qn), compute_uv=False)[-1]
        if show and a.ticks and k % a.every == 0:
            ex = getattr(solver, 'dbg', '')
            print(f'  t{k:4d} |c|={nc:.3f} al={al/max(nc,1e-9):6.3f} of={of/max(nc,1e-9):6.3f} |wa|={np.linalg.norm(wa):.3f} smin={sm:.3f} q={np.round(qn,3)} qd={np.round(qd,2)} qdd={qdd:5.1f} {ex}')
        q = qn
print('final q', np.round(q, 3))
