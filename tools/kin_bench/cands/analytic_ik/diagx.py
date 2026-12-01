"""Per-tick trace of a scenario. python3 cands/analytic_ik/diag.py <scenario> [solver.py] [t0 t1] [params-json]"""
import sys, os, json
sys.path.insert(0, 'bench')
import numpy as np
from kin import ArmKin, rot_exp, rot_log
import run, scenarios
name = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else 'cands/analytic_ik/solver.py'
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0, 1e9)
params = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
kin = ArmKin(); mod = run.load_solver(path)
if name.startswith('sweep:'):
    key = int(name[6:]); rng = np.random.default_rng(5)
    for i in range(key + 1):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + key, 4.0, 1.0))
    for d_, v_, w_ in sc['segs']: print('seg', round(d_, 2), np.round(v_, 3), np.round(w_, 3))
else:
    import importlib.util as iu; spec = iu.spec_from_file_location('xs', 'cands/analytic_ik/extra_scenarios.py'); xs = iu.module_from_spec(spec); spec.loader.exec_module(xs)
    sc = (xs.build(kin) if name in xs.build(kin) else scenarios.build(kin))[name]
s = mod.make_solver(kin, run.DT, **params)
q = np.array(sc['q0'], float); s.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); t = 0.0
WT = run.WT
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for _ in range(int(round(dur / run.DT))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
        st0 = dict(s.stats) if hasattr(s, 'stats') else {}
        qn = s.step(q.copy(), cmd.copy())
        st = {k: s.stats[k] - st0.get(k, 0) for k in s.stats} if hasattr(s, 'stats') else {}
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / run.DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / run.DT])
        wa, wc = WT @ xa, WT @ cmd
        nc = np.linalg.norm(wc)
        al = wa @ wc / nc if nc > 0.01 else 0; of = np.linalg.norm(wa - al * wc / nc) if nc > 0.01 else np.linalg.norm(wa)
        if t0 <= t <= t1:
            flags = ''.join(k[0] for k, v in st.items() if v and k != 'ticks')
            print(f'{t:5.2f} s{si} q={np.array2string(qn, precision=3, suppress_small=True, max_line_width=200)} '
                  f'nc={nc:.3f} al={al:.3f} off={of:.3f} qd={np.max(np.abs(qn-q))/run.DT:.2f} {flags}')
        q = qn; t += run.DT
