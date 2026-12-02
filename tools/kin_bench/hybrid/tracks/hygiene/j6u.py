import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
which = sys.argv[3]; every = int(sys.argv[4]); t0 = int(sys.argv[5]); t1 = int(sys.argv[6])
a6 = kin.R_world_base @ kin.frames(G.READY)[1][5]
if which == 'j6': q = G.READY.copy(); segs = [(10.0, G.O, G.WR * a6)]
elif which == 'boot_yaw': q = np.zeros(6); segs = [(2.0, G.O, G.WR * G.Z)]
s = mod.make_solver(kin, G.DT, **params); s.reset(q.copy()); cmd = np.zeros(6); t = 0
for dur, v, w in segs:
    tgt = np.concatenate([kin.R_world_base.T @ v, kin.R_world_base.T @ w])
    for _ in range(int(round(dur / G.DT))):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        if t0 <= t <= t1 and t % every == 0:
            i = s.info(); dp = np.linalg.norm(kin.fk(qn)[:3,3]-kin.fk(q)[:3,3])/G.DT*1000
            print(f"t={t} q={np.round(qn,3)} u={i['unwanted_ratio']:.2f} resp={i.get('pin_responsibility',0):.2f} pin={i.get('pinned')} sa={i['s_ang']:.2f} g={i['swing_gate']:.2f} trans={dp:.1f}mm/s '{i['limiting']}'")
        q = qn; t += 1
