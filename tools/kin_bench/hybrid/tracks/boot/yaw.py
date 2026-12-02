"""yaw.py solver.py 'p1;p2' [every]-> boot_yaw trace: q, s_l, s_a, boot level, translation"""
import json, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench'); sys.path.insert(0, ROOT + '/hybrid')
import run, gates as G
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
PL = [json.loads(x) for x in sys.argv[2].split(';')] if len(sys.argv) > 2 else [{}]
ev = int(sys.argv[3]) if len(sys.argv) > 3 else 20
for P in PL:
    s = mod.make_solver(kin, 0.01, **P); q = np.zeros(6); s.reset(q.copy()); p0 = kin.fk(q)[:3, 3]
    cmd = np.zeros(6); tgt = np.concatenate([np.zeros(3), kin.R_world_base.T @ (G.WR * G.Z)])
    print(json.dumps(P))
    for k in range(200):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        q = s.step(q.copy(), cmd.copy()); i = s.info
        if k % ev == 0 or k == 199:
            print(f' k{k:3d} q {np.round(q,3)} sl {i["s_l"]:.2f} sa {i["s_a"]:.2f} u {i["u"]:.2f} bt {i.get("boot",0):.2f} tr {np.linalg.norm(kin.fk(q)[:3,3]-p0):.4f}')
