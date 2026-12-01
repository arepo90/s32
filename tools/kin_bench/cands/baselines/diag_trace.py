"""Per-tick trace of a solver on one scenario: python3 cands/baselines/diag_trace.py <solver> <scenario> [every] [params-json]
Prints t, seg, q, weighted smin, unweighted cond, achieved |qd|, along/off per tick, and solver.status if present."""
import sys, json, numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin, rot_log
import run, scenarios
kin = ArmKin(); W = np.diag([1, 1, 1, .25, .25, .25])
mod = run.load_solver(sys.argv[1])
if sys.argv[2].startswith('sweep:'):
    i = int(sys.argv[2][6:]); rng = np.random.default_rng(5)
    q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(i + 1)]
    sc = dict(q0=q0s[i], segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
else:
    sc = scenarios.build(kin)[sys.argv[2]]
every = int(sys.argv[3]) if len(sys.argv) > 3 else 10
params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
s = mod.make_solver(kin, run.DT, **params); q = np.asarray(sc['q0'], float); s.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); k = 0
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    for _ in range(int(round(dur / run.DT))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / run.DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / run.DT])
        wa, wc = W @ xa, W @ cmd; nc = np.linalg.norm(wc)
        al = wa @ wc / nc if nc > 1e-9 else 0; of = np.linalg.norm(wa - al * wc / nc) if nc > 1e-9 else np.linalg.norm(wa)
        if k % every == 0:
            J = kin.jacobian(qn); sv = np.linalg.svd(J, compute_uv=False); sw = np.linalg.svd(W @ J, compute_uv=False)
            print(f't={k*run.DT:5.2f} s{si} q={np.round(qn,3)} wsmin={sw[-1]:.4f} cond={sv[0]/max(sv[-1],1e-300):8.1f} '
                  f'qd={np.round((qn-q)/run.DT,2)} al={al/max(nc,1e-9):.2f} off={of/max(nc,1e-9):.2f} {getattr(s,"status","")}')
        q = qn; k += 1
