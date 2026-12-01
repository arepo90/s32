"""Angle between a command and the twist subspace reachable with one joint locked."""
import sys; sys.path.insert(0, 'bench')
import numpy as np
from kin import ArmKin
k = ArmKin(); W = np.diag([1, 1, 1, .25, .25, .25]); Rw = k.R_world_base
def ang(q, lock, cw):
    J = W @ k.jacobian(np.array(q, float)); Jl = np.delete(J, lock, axis=1)
    c = W @ np.concatenate([Rw.T @ cw[:3], Rw.T @ cw[3:]]); c /= np.linalg.norm(c)
    Q, _ = np.linalg.qr(Jl); f = Q @ (Q.T @ c)
    th = np.degrees(np.arccos(min(1, np.linalg.norm(f))))
    return th, np.linalg.norm(f) ** 2, np.linalg.norm(f) * np.sqrt(max(0, 1 - np.linalg.norm(f) ** 2))
for q, lock, cw, nm in [([0, -2.66, 2.64, 0, -1.571, 0], 4, [.15, 0, 0, 0, 0, 0], 'elbow seg0 +x J5 locked'),
                        ([0, -2.66, 2.64, 0, -1.571, 0], 4, [0, 0, .15, 0, 0, 0], 'elbow seg1 +z J5 locked'),
                        ([0.039, -1.882, 0.943, 0.17, -1.571, -0.136], 4, [0, 0, -.139, 0, 0, 0], 'rj seg12'),
                        ]:
    print(nm, 'theta %.1f deg  proj progress %.2f off %.2f' % ang(q, lock, np.array(cw)))
