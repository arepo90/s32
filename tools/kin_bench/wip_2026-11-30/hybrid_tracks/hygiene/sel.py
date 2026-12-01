"""selected metrics fast. usage: sel.py solver.py '<params json>' [names...]"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
names = sys.argv[3:] or ['joint_limit_roll', 'random_joystick', 'random_joystick_fast', 'big_yaw', 'chatter_wrist', 'random_holdout', 'random_holdout_boot', 'j6', 'boot_yaw', 'shoulder_wrist']
vs = S.build(kin); hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
out = {}
for n in names:
    if n in vs or n in hs:
        out[n] = round(R.run_scenario(mod, kin, (vs.get(n) or hs.get(n)), params)['progress'], 3)
    elif n == 'j6':
        a6 = kin.R_world_base @ kin.frames(G.READY)[1][5]
        Q, C = G.episode(mod, kin, G.READY, [(10.0, G.O, G.WR * a6)], params)
        hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
        out[n] = 0.0 if hit is None else round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3])), 4)
    elif n == 'boot_yaw':
        Q, C = G.episode(mod, kin, np.zeros(6), [(2.0, G.O, G.WR * G.Z)], params)
        out[n] = (round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3])), 4), round(G.metrics(kin, Q, C)['progress'], 3))
    elif n == 'shoulder_wrist':
        qs = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0])
        Q, C = G.episode(mod, kin, qs, [(1.5, G.V * G.Y, G.O), (1.5, -G.V * G.Y, G.O)], params)
        out[n] = round(G.metrics(kin, Q, C)['progress'], 3)
print(sys.argv[2], json.dumps(out))
