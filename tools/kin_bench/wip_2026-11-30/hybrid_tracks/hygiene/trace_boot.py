import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
s = mod.make_solver(kin, G.DT, **params); q = np.zeros(6); s.reset(q.copy()); cmd = np.zeros(6)
tgt = np.concatenate([np.zeros(3), kin.R_world_base.T @ (G.WR * G.Z)])
for t in range(200):
    cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
    qn = s.step(q.copy(), cmd.copy()); q = qn
    if t % 5 == 0 and hasattr(s, 'info'):
        i = s.info(); print(f"t={t*G.DT:4.2f} q={np.round(q,3)} p={np.round(kin.fk(q)[:3,3],3)} sl={i['s_lin']:.2f} sa={i['s_ang']:.2f} u={i['unwanted_ratio']:.2f} g={i['swing_gate']:.2f} pin={i.get('pinned')} resp={i.get('pin_responsibility',0):.2f} '{i['limiting']}'")
