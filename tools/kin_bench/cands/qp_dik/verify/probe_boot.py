import os, sys, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'holdout')
import run
from kin import ArmKin, rot_log
import holdout_scenarios as H
kin = ArmKin(); mod = run.load_solver('cands/qp_dik/solver.py')
sc = H.build(kin)['random_holdout_boot']
s = mod.make_solver(kin, 0.01); q = np.zeros(6); s.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); WT = np.array([1,1,1,.25,.25,.25])
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    al = of = cm = 0; acts=set(); sl=[]; sa=[]; gates=0
    for _ in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = WT*np.concatenate([(Tb[:3,3]-Ta[:3,3])/.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/.01]); wc = WT*cmd
        nc = np.linalg.norm(wc)
        if nc > .01:
            a = xa @ wc / nc; al += a; of += np.linalg.norm(xa - a*wc/nc); cm += nc
        i = s.info; sl.append(i.get('s_l',1)); sa.append(i.get('s_a',1)); gates += i.get('gate',0) > 0
        for a_ in i.get('act', []): acts.add(int(a_))
        q = qn
    if si in (5,6,7,14,15,16,22,23):
        print(si, 'dur %.2f'%dur, 'v', np.round(vw,3), 'w', np.round(ww,3), 'prog %.3f off %.3f'%(al/max(cm,1e-9), of/max(cm,1e-9)),
              's_l %.2f s_a %.2f'%(np.mean(sl), np.mean(sa)), 'gate ticks', gates, 'active', sorted(acts), 'q', np.round(q,3))
