"""At pinned ticks: compare the QP's along ratio with the best zero-translation along ratio
(rotation about the tool point using only the free joints). usage: subsp.py solver.py '<params>' names..."""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
vs = S.build(kin); hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
a6 = kin.R_world_base @ kin.frames(G.READY)[1][5]
extra = {'j6': dict(q0=G.READY, segs=[(10.0, G.O, G.WR * a6)])}
for n in sys.argv[3:]:
    sc = vs.get(n) or hs.get(n) or extra[n]
    s = mod.make_solver(kin, G.DT, **params); q = np.array(sc['q0'], float); s.reset(q.copy()); cmd = np.zeros(6)
    t = 0; trans = 0.0; rows = []
    for dur, vw, ww in sc['segs']:
        tgt = np.concatenate([kin.R_world_base.T @ vw, kin.R_world_base.T @ ww])
        for _ in range(int(round(dur / G.DT))):
            cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
            i = s.info()
            pins = i.get('pinned') or []
            if pins and np.linalg.norm(cmd[3:]) > 0.1 and np.linalg.norm(cmd[:3]) < 1e-6:
                free = [k for k in range(6) if not any(p.startswith(f'J{k+1}') for p in pins)]
                J = kin.jacobian(q)
                Jf = J[:, free]
                _, sv, vt = np.linalg.svd(Jf[:3])
                N = vt[3:].T  # null of translation rows
                Rr = Jf[3:] @ N
                w = cmd[3:] / np.linalg.norm(cmd[3:])
                Uq, Sq, _ = np.linalg.svd(Rr, full_matrices=False)
                Uk = Uq[:, Sq > 1e-3]
                pw = Uk @ (Uk.T @ w)
                Ta, Tb = kin.fk(q), kin.fk(qn)
                dp = np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / G.DT
                dr = G.rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / G.DT
                al = dr @ cmd[3:] / np.linalg.norm(cmd[3:]) ** 2
                rows.append((t, pins, round(float(al), 2), round(dp * 1000, 1), round(float(pw @ w), 2), len(Sq[Sq > 1e-3])))
            q = qn; t += 1
    print('==', n)
    for r in rows[::15]:
        print('  t=%d pins=%s qp_along_ratio=%s trans_mm/s=%s  zero-trans best along=%s rank=%d' % r)
