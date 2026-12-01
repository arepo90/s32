import sys, time, pickle, numpy as np
sys.path.insert(0, 'bench')
import run
from kin import ArmKin
kin = ArmKin(); rng = np.random.default_rng(0)
mod = run.load_solver('cands/null_escape/solver.py')
sv = mod.make_solver(kin, 0.01)
err = 0
for _ in range(500):
    q = rng.uniform(kin.lower, kin.upper)
    R, p, J = sv.fk.fkj(q); T = kin.fk(q)
    err = max(err, np.abs(J - kin.jacobian(q)).max(), np.abs(R - T[:3, :3]).max(), np.abs(p - T[:3, 3]).max())
print('FastKin vs kin max abs err', err)
# sign check: a small commanded twist in well-conditioned pose produces matching FK motion
q = np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0]); sv.reset(q)
tw = np.array([0.03, -0.02, 0.01, 0.1, -0.2, 0.05])
for _ in range(60): qn = sv.step(q, tw); q = qn
qa = q.copy(); qb = sv.step(q, tw)
Ta, Tb = kin.fk(qa), kin.fk(qb)
v = (Tb[:3, 3] - Ta[:3, 3]) / 0.01
from kin import rot_log
w = rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / 0.01
print('cmd', tw, '\nmeas', np.round(np.r_[v, w], 4))
# memory growth of info dict
sv = mod.make_solver(kin, 0.01); q = np.array([0.0, -1.7, 0.969, 0.0, 0.0, 0.0]); sv.reset(q)
z = kin.frames(q)[1]; lost = np.cross(z[3], z[4]); lost /= np.linalg.norm(lost)
tw = np.r_[np.zeros(3), 0.5 * lost]
for k in range(1000):
    q = sv.step(q, tw)
    if k == 99: n100 = len(sv.info.get('probes', [])); b100 = len(pickle.dumps(sv.info))
print('info["probes"] entries after 100 / 1000 steps:', n100, len(sv.info.get('probes', [])), ' pickled bytes', b100, len(pickle.dumps(sv.info)))
# alternate zero / nonzero stick does not clear info
for k in range(10): q = sv.step(q, np.zeros(6))
print('after zero stick entries', len(sv.info.get('probes', [])))
