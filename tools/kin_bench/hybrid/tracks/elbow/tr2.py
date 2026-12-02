import sys, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import warnings; warnings.filterwarnings('ignore')
import gates as G
from kin import ArmKin, rot_log
kin = ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
V, X, Y, Z, O, WR = G.V, G.X, G.Y, G.Z, G.O, G.WR
which = sys.argv[3] if len(sys.argv) > 3 else 'sw'
cases = {'sw': (np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0]), [(1.5, V * Y, O), (1.5, -V * Y, O)]),
         'combo': (np.array([0.0, -2.3, 2.9727, 0.0, 0.0, 0.0]), [(1.0, -V * X, O), (1.0, V * Z, O), (1.0, O, WR * Z), (1.0, O, WR * Y), (0.5, O, O)]),
         'shb': (np.array([0.4, -0.682207, 1.34, 0.3, 0.6, 0]), [(1.5, V * Y, O)]),
         'sw0rx': (np.array([0.0, -1.0, 2.97289, 0, 0, 0]), [(1.5, O, WR * X)]),
         'stp': (np.array([0.3, -1.2, 2.98289, 0.2, 0.5, 0.1]), [(1.5, -V * Z, O)]),
         'c36': (np.array([-0.503522, -0.930501, 1.87449, 1.372671, -1.174899, -0.266519]), [(1.5, np.array([0.072377, -0.131383, 0.0]), O)]),
         'rab': (np.array(G.READY), [(6.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)])}
if which.startswith('case'):
    import json as _j
    cs = _j.load(open(os.path.join(ROOT, 'trap', 'cases.json')))
    cc = cs['cases'][int(which[4:])]
    q0 = np.array(cs['configs'][cc['cfg']]['q0'])
    segs = [(1.0, np.array(cc['v_world']), np.array(cc['w_world']))]
    print('case', cc['cat'], cc['cmd'], cc['label'], 'q0', np.round(q0, 3))
else:
    q0, segs = cases[which]
s = mod.make_solver(kin, G.DT, **params); q = q0.copy(); s.reset(q.copy()); cmd = np.zeros(6); Rw = kin.R_world_base
every = int(os.environ.get('EVERY', 10)); t = 0
Wm = np.array([1, 1, 1, .25, .25, .25])
for dur, v, w in segs:
    tgt = np.concatenate([Rw.T @ v, Rw.T @ w]); al = cm = of = 0
    for _ in range(int(round(dur / G.DT))):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = Wm * np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]); wc = Wm * cmd * G.DT; nc = np.linalg.norm(wc)
        a = xa @ wc / nc if nc > 0 else 0
        if nc > 0: al += a; cm += nc; of += np.linalg.norm(xa - a * wc / nc)
        if t % every == 0:
            i = s.info
            print('%4d q %s prog %.2f off %.2f sl %.2f sa %.2f smin %.3f gate %.2f sh %+.3f u %.2f' % (t, np.round(qn, 3), a / nc if nc else 0, np.linalg.norm(xa - a * wc / nc) / nc if nc else 0, i.get('s_l', 0), i.get('s_a', 0), i.get('smin', 0), i.get('gate', 0), i.get('sh', 0), i.get('u', 0)))
        q = qn; t += 1
    print('SEG prog %.3f off %.3f' % (al / max(cm, 1e-9), of / max(cm, 1e-9)))
