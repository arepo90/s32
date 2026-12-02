"""case.py solver.py id[,id] 'p1;p2' [every] -> tick trace of trapfind cases"""
import json, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench')
import run
from kin import ArmKin, rot_log
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
C = json.load(open(ROOT + '/trap/cases.json')); cs = {c['id']: dict(c, q0=C['configs'][c['cfg']]['q0']) for c in C['cases']}
PL = [json.loads(x) for x in sys.argv[3].split(';')] if len(sys.argv) > 3 else [{}]
ev = int(sys.argv[4]) if len(sys.argv) > 4 else 10
WT = np.array([1, 1, 1, .25, .25, .25])
for cid in [int(x) for x in sys.argv[2].split(',')]:
    c = cs[cid]
    for P in PL:
        s = mod.make_solver(kin, 0.01, **P); q = np.array(c['q0'], float); s.reset(q.copy())
        tgt = np.concatenate([kin.R_world_base.T @ np.array(c['v_world']), kin.R_world_base.T @ np.array(c['w_world'])])
        cmd = np.zeros(6); al = cm = 0
        print(cid, c['cmd'], np.round(q, 3), json.dumps(P))
        for k in range(100):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = s.step(q.copy(), cmd.copy()); i = s.info
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = WT * np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / .01
            wc = WT * cmd; nc = np.linalg.norm(wc); a = xa @ wc / max(nc, 1e-9); al += a; cm += nc
            if k % ev == 0 or k == 99:
                print(f'  k{k:3d} q {np.round(qn,3)} qd {np.round((qn-q)/.01,2)} prog {a/max(nc,1e-9):.2f} sl {i["s_l"]:.2f} sa {i["s_a"]:.2f} u {i["u"]:.2f} bt {i.get("boot",0):.2f} act {list(i.get("act",[]))}')
            q = qn
        print('  total prog %.3f' % (al / cm))
