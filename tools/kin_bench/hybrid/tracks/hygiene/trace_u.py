"""Where does progress come from at a pinned joint? Buckets bench along/off by (pinned, u, resp).
usage: trace_u.py solver.py '<params json>' [names...]   (names: visible/holdout scenario names, j6)"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
vs = S.build(kin); hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
a6 = kin.R_world_base @ kin.frames(G.READY)[1][5]
extra = {'j6': dict(q0=G.READY, segs=[(10.0, G.O, G.WR * a6)]),
         'boot_yaw': dict(q0=np.zeros(6), segs=[(2.0, G.O, G.WR * G.Z)])}
UB = [0, 0.5, 1.0, 1.5, 2, 3, 5, 1e9]
for n in sys.argv[3:]:
    sc = vs.get(n) or hs.get(n) or extra[n]
    s = mod.make_solver(kin, G.DT, **params); q = np.array(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6)
    acc = {}
    tr = 0.0
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
        for _ in range(int(round(dur / G.DT))):
            cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = G.W @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], G.rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / G.DT
            wc = G.W @ cmd; nc = np.linalg.norm(wc)
            q = qn
            if nc < 0.01:
                continue
            al = xa @ wc / nc; of = np.linalg.norm(xa - al * wc / nc)
            i = s.info()
            pin = bool(i.get('pinned'))
            u = i['unwanted_ratio']
            ub = next(k for k in range(len(UB) - 1) if u < UB[k + 1])
            key = (pin, ub, round(min(i.get('pin_responsibility', 0.0), 0.99), 1) if pin else -1)
            a = acc.setdefault(key, [0, 0.0, 0.0, 0.0])
            a[0] += 1; a[1] += nc * G.DT; a[2] += al * G.DT; a[3] += of * G.DT
    tot = sum(a[1] for a in acc.values())
    print(f'== {n}  total cmd {tot:.3f}  progress {sum(a[2] for a in acc.values())/tot:.3f}')
    for k in sorted(acc):
        a = acc[k]
        print(f'  pin={int(k[0])} u=[{UB[k[1]]:.1f},{UB[k[1]+1]:.1f}) resp={k[2]:5.1f} ticks={a[0]:4d} cmd%={100*a[1]/tot:5.1f} '
              f'along%={100*a[2]/tot:6.2f} (ratio {a[2]/a[1]:.2f}) off/along={a[3]/max(a[2],1e-9):.2f}')
