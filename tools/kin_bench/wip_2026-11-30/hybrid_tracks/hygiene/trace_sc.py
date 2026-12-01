"""trace a bench scenario tick by tick with info(). usage: trace_sc.py solver.py visible|holdout name [params] [every]"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S
kin = G.ArmKin(); mod = G.load(sys.argv[1])
sc = (S.build(kin) if sys.argv[2] == 'visible' else G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin))[sys.argv[3]]
params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
every = int(sys.argv[5]) if len(sys.argv) > 5 else 10
s = mod.make_solver(kin, G.DT, **params); q = np.array(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6); t = 0
for dur, vw, ww in sc['segs']:
    tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
    for _ in range(int(round(dur / G.DT))):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = G.W @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], G.rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / G.DT
        wc = G.W @ cmd; nc = np.linalg.norm(wc); al = xa @ wc / nc if nc > 1e-9 else 0; of = np.linalg.norm(xa - al * wc / nc) if nc > 1e-9 else 0
        q = qn
        if t % every == 0:
            i = s.info()
            print(f"t={t*G.DT:5.2f} q={np.round(q,3)} al/c={al/max(nc,1e-9):.2f} of/c={of/max(nc,1e-9):.2f} sl={i['s_lin']:.2f} sa={i['s_ang']:.2f} u={i['unwanted_ratio']:.2f} g={i['swing_gate']:.2f} pin={i.get('pinned')} {i['active_ids']} '{i['limiting']}'")
        t += 1
