"""Sweep-episode forensics: python3 cands/baselines/diag_sweep.py <solver> [n] [params]
Per episode: ticks with vel_viol (and whether only tick 0), drift, off, progress, start wsmin/cond,
whether q0 lies inside the 0.1 rad margin band.  Prints a categorised summary."""
import sys, json, numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin, rot_log
import run, scenarios
kin = ArmKin(); W = np.diag([1, 1, 1, .25, .25, .25])
mod = run.load_solver(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
rng = np.random.default_rng(5); rows = []
for i in range(N):
    q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
    segs = scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0)
    s = mod.make_solver(kin, run.DT, **params); q = q0.copy(); s.reset(q.copy()); cmd = np.zeros(6); k = 0
    vv, drift, offd, cd, ald, stk, ct = [], 0.0, 0.0, 0.0, 0.0, 0, 0
    for dur, vw, ww in segs:
        tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
        for _ in range(int(round(dur / run.DT))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], run.A_LIN), run.ramp(cmd[3:], tgt[3:], run.A_ANG)])
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = W @ np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / run.DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / run.DT])
            wc = W @ cmd; nc = np.linalg.norm(wc)
            if nc > 0.01:
                al = xa @ wc / nc; ald += al * run.DT; offd += np.linalg.norm(xa - al * wc / nc) * run.DT; cd += nc * run.DT
                ct += 1; stk += al / nc < 0.1
            elif nc < 1e-9:
                drift += np.linalg.norm(xa) * run.DT
            if np.any(np.abs(qn - q) / run.DT > 1.02 * 1.5): vv.append(k)
            q = qn; k += 1
    J = kin.jacobian(q0); sv = np.linalg.svd(J, compute_uv=False); sw = np.linalg.svd(W @ J, compute_uv=False)[-1]
    inband = bool(np.any((q0 - kin.lower < 0.1) | (kin.upper - q0 < 0.1)))
    rows.append(dict(i=i, vv=vv, drift=drift, off=offd / max(cd, 1e-9), P=ald / max(cd, 1e-9), stuck=stk / max(ct, 1),
                     cond=sv[0] / max(sv[-1], 1e-300), wsmin=sw, inband=inband))
vvep = [r for r in rows if r['vv']]
print('vel_viol episodes', len(vvep), ' only-tick0:', sum(r['vv'] == [0] for r in vvep), ' q0 in 0.1 margin band:', sum(r['inband'] for r in vvep),
      ' (all in-band episodes:', sum(r['inband'] for r in rows), ')')
for key in ['drift', 'off']:
    top = sorted(rows, key=lambda r: -r[key])[:6]
    print(f'top {key}:', [(r['i'], round(r[key], 3), round(r['P'], 2), round(r['cond'], 1), round(r['wsmin'], 3)) for r in top])
st = np.array([r['stuck'] for r in rows]); c = np.array([r['cond'] for r in rows]); P = np.array([r['P'] for r in rows])
for lo, hi in [(0, 17), (17, 30), (30, 43), (43, np.inf)]:
    m = (c >= lo) & (c < hi)
    if m.any(): print(f'start cond in [{lo},{hi}): n={m.sum():3d}  progress={P[m].mean():.3f} stuck={st[m].mean():.3f} off={np.mean([r["off"] for r, mm in zip(rows, m) if mm]):.3f}')
ws = np.array([r['wsmin'] for r in rows])
for lo, hi in [(0, 0.03), (0.03, 0.06), (0.06, 1)]:
    m = (ws >= lo) & (ws < hi)
    if m.any(): print(f'start wsmin in [{lo},{hi}): n={m.sum():3d}  progress={P[m].mean():.3f} stuck={st[m].mean():.3f} off={np.mean([r["off"] for r, mm in zip(rows, m) if mm]):.3f}')
