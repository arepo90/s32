"""Targeted probes for the hygiene track: j6_hold, oor_q0, nan_twist, joint_limit_roll, big_yaw.
usage: python3 probe.py <solver.py> [params-json] [--trace]"""
import json, os, sys, time
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
kin = G.ArmKin()
mod = G.load(sys.argv[1])
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else {}
trace = '--trace' in sys.argv
READY, O, V, WR = G.READY, G.O, G.V, G.WR

def ep_info(q0, segs, every=50, inject=None):
    """like G.episode but also collects info() each tick"""
    s = mod.make_solver(kin, G.DT, **params); q = np.asarray(q0, float).copy(); s.reset(q.copy())
    cmd = np.zeros(6); Q, C, I = [q.copy()], [], []; t = 0
    for dur, v, w in segs:
        tgt = np.concatenate([kin.R_world_base.T @ v, kin.R_world_base.T @ w])
        for _ in range(int(round(dur / G.DT))):
            cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
            tw = cmd.copy()
            if inject is not None and t == inject: tw[:] = np.nan
            q = np.asarray(s.step(q.copy(), tw), float); Q.append(q.copy()); C.append(cmd.copy())
            inf = s.info() if hasattr(s, 'info') and callable(s.info) else {}
            I.append(inf)
            if trace and t % every == 0:
                print(f"  t={t*G.DT:5.2f} q={np.round(q,3)} sl={inf.get('s_lin',0):.3f} sa={inf.get('s_ang',0):.3f} "
                      f"u={inf.get('unwanted_ratio',0):.2f} gate={inf.get('swing_gate',0):.2f} act={inf.get('active_ids')} '{inf.get('limiting')}'")
            t += 1
    return np.array(Q), np.array(C), I

a6 = kin.R_world_base @ kin.frames(READY)[1][5]
print('j6_hold')
Q, C, I = ep_info(READY, [(10.0, O, WR * a6)])
hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
print(' hit tick', hit, 'creep_m', None if hit is None else float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3])),
      'final limiting:', I[-1].get('limiting'))
q0 = READY.copy(); q0[2] = kin.upper[2] + 0.05
print('oor_q0')
Q, C, I = ep_info(q0, [(1.0, V * G.Z, O)], every=5)
jump = float(np.max(np.abs(np.diff(Q, axis=0))))
k_in = next((k for k in range(len(Q)) if Q[k][2] <= kin.upper[2]), None)
print(' jump', jump, '(<=', 1.02*1.5*G.DT, ') final q3-upper', Q[-1][2]-kin.upper[2], 'inside at tick', k_in,
      'progress', G.metrics(kin, Q, C)['progress'], 'first info:', I[0].get('limiting'))
print('nan_twist')
Q, C, I = ep_info(READY, [(0.5, V * G.X, O), (1.0, V * G.X, O)], inject=30)
print(' finite', bool(np.all(np.isfinite(Q))), 'prog', G.metrics(kin, Q, C, slice(80, 150))['progress'], 'info@30', I[30].get('limiting'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run as R, scenarios as S
hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
vs = S.build(kin)
for name, sc in (('joint_limit_roll', vs['joint_limit_roll']), ('big_yaw', hs['big_yaw'])):
    r = R.run_scenario(mod, kin, sc, params)
    print(name, {k: r[k] for k in ('progress', 'off', 'stuck', 'lim_viol', 'vel_viol', 'qdd_pk', 'ms_p99') if k in r}, r.get('segs'))
