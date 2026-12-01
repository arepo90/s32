import sys, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin, rot_log
from scenarios import V, W
kin = ArmKin(); Rw = kin.R_world_base; WT = np.array([1,1,1,.25,.25,.25])
q0 = np.array([0.0, -2.3, 2.9727, 0.0, 0.0, 0.0])
z = kin.frames(q0)[1]; n = np.cross(z[3], z[4]); lw = Rw @ (n / np.linalg.norm(n))
X = np.eye(3)[0]; O = np.zeros(3)
segs = [(2.0, V * X, W * lw), (1.5, -V * X, O), (0.5, O, O)]
for sol in ('cands/qp_dik/solver.py', 'bench/solvers/dls_baseline.py'):
    mod = run.load_solver(sol); s = mod.make_solver(kin, 0.01); q = q0.copy(); s.reset(q.copy()); cmd = np.zeros(6)
    print(sol.split('/')[-1])
    for si, (dur, vw, ww) in enumerate(segs):
        tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww]); al = of = cm = 0
        for k in range(int(round(dur / 0.01))):
            cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
            qn = np.asarray(s.step(q.copy(), cmd.copy()), float); Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = WT * np.concatenate([(Tb[:3,3]-Ta[:3,3])/.01, rot_log(Tb[:3,:3]@Ta[:3,:3].T)/.01]); wc = WT * cmd; nc = np.linalg.norm(wc)
            if nc > .01: a = xa @ wc / nc; al += a; of += np.linalg.norm(xa - a * wc / nc); cm += nc
            q = qn
            if (k + 1) % 25 == 0 and si == 1:
                print('  seg1 t=%.2f prog %.3f off %.3f q %s' % ((k+1)*.01, al/cm, of/cm, np.round(q, 3)))
        print('  seg', si, 'prog %.3f off %.3f' % (al / max(cm, 1e-9), of / max(cm, 1e-9)), np.round(q, 3))
