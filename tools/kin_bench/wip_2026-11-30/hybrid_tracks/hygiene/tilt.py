import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin); vs = S.build(kin)
for n, sc in (('big_yaw', hs['big_yaw']), ('joint_limit_roll', vs['joint_limit_roll'])):
    r = R.run_scenario(mod, kin, sc, params); print(n, 'prog', round(r['progress'], 3), 'off', round(r['off'], 3), 'stuck', round(r['stuck'], 3), r.get('segs'))
a6w = kin.R_world_base @ kin.frames(G.READY)[1][5]
Q, C = G.episode(mod, kin, G.READY, [(10.0, G.O, G.WR * a6w)], params)
hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
T0, T1 = kin.fk(Q[hit]), kin.fk(Q[-1])
a6b = kin.R_world_base.T @ a6w
rv = G.rot_log(T1[:3, :3] @ T0[:3, :3].T)
along = rv @ a6b
print('j6: creep_m', round(float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])), 4), 'rot along axis (rad)', round(float(along), 3), 'tilt off-axis (rad)', round(float(np.linalg.norm(rv - along * a6b)), 3), 'q_end', np.round(Q[-1], 3))
