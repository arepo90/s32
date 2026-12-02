import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '../../bench'); sys.path.insert(0, '..')
import gates as G
from kin import ArmKin
kin = ArmKin(); mod = G.load('solver.py')
cases = {'shb': ([0.4, -0.682207, 1.34, 0.3, 0.6, 0], G.V * G.Y), 'shb-': ([0.4, -0.682207, 1.34, 0.3, 0.6, 0], -G.V * G.Y),
         'c12': ([1.036373, -0.530888, 0.999863, 1.00555, -0.224395, 0.812749], np.array([-0.129084, -0.076402, 0.0])),
         'c36': ([-0.503522, -0.930501, 1.87449, 1.372671, -1.174899, -0.266519], np.array([0.072377, -0.131383, 0.0]))}
class Wrap:
    def __init__(s, side): s.side = side
    def make_solver(s, kin, dt, **p):
        sv = mod.make_solver(kin, dt, **p); r0 = sv.reset
        def reset(q0): r0(q0); sv.sh_side = s.side
        sv.reset = reset; return sv
for n, (q0, v) in cases.items():
    out = []
    for side in (0.0, 1.0, -1.0):
        Q, C = G.episode(Wrap(side), kin, np.array(q0), [(1.5, v, G.O)], {})
        out.append(G.metrics(kin, Q, C)['progress'])
    Q, C = G.episode(mod, kin, np.array(q0), [(1.5, v, G.O)], {'sh_escape': False})
    print(n, 'probe %.2f  +1 %.2f  -1 %.2f  off %.2f' % (*out, G.metrics(kin, Q, C)['progress']))
