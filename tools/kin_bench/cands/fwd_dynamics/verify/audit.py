import sys, os, math, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
kin = ArmKin()
mod = run.load_solver(os.path.join(ROOT, 'cands/fwd_dynamics/solver.py'))
from fastkin import FastKin
fk = FastKin(kin, None)
rng = np.random.default_rng(0)
mx = 0
for _ in range(500):
    q = rng.uniform(kin.lower, kin.upper)
    R, p, J, _ = fk.fk_jac(q)
    T = kin.fk(q); Jk = kin.jacobian(q)
    mx = max(mx, np.abs(R - T[:3,:3]).max(), np.abs(p - T[:3,3]).max(), np.abs(J - Jk).max())
print('fastkin parity max abs err', mx)
# inertia SPD check
fk2 = FastKin(kin, mod.URDF)
mineig = 1e9
for _ in range(500):
    q = rng.uniform(kin.lower, kin.upper)
    fr = fk2.fk_jac(q)[3]
    M = fk2.inertia(fr)
    mineig = min(mineig, np.linalg.eigvalsh(0.3*M+0.004*np.eye(6)).min())
print('min eig M_v', mineig)
# exact singular probes: q exactly singular, commands exactly along lost directions, zeros, huge, NaN
probes = {}
Rw = kin.R_world_base
def lost_wrist(q):
    _, z, _ = kin.frames(np.asarray(q, float)); l = np.cross(z[3], z[4]); return l/np.linalg.norm(l)
cases = [
 ('zero_lost', np.zeros(6), np.r_[0,0,0, 0.5*lost_wrist(np.zeros(6))]),
 ('zero_neg_lost', np.zeros(6), np.r_[0,0,0, -0.5*lost_wrist(np.zeros(6))]),
 ('stretch_wrist', np.array([0,-2.3,2.9727,0,0,0.]), np.r_[0.15,0,0,0,0,0]),
 ('stretch_wrist_lost', np.array([0,-2.3,2.9727,0,0,0.]), np.r_[0,0,0,0.5*lost_wrist([0,-2.3,2.9727,0,0,0])]),
 ('all_limits_lo', kin.lower.copy(), np.r_[0.15,0.15,0.15,0.5,0.5,0.5]),
 ('all_limits_hi', kin.upper.copy(), -np.r_[0.15,0.15,0.15,0.5,0.5,0.5]),
 ('j4_at_lim_q5_0', np.array([0,-1.7,0.969,1.5708,0,1.5708]), np.r_[0,0,0,0.5*lost_wrist([0,-1.7,0.969,1.5708,0,1.5708])]),
 ('tiny_cmd', np.zeros(6), np.r_[1e-7,0,0,0,0,0]),
 ('tiny_cmd2', np.zeros(6), np.r_[0,0,0,0,0,1e-5]),
 ('huge_cmd', np.array([0,-1.7,0.969,0,-0.9,0]), np.r_[10,10,10,10,10,10.]),
]
for name, q0, tw in cases:
    s = mod.make_solver(kin, 0.01); s.reset(q0.copy()); q = q0.copy()
    bad = False; vmax=0; lim=0
    for k in range(300):
        qn = s.step(q.copy(), tw)
        if not np.all(np.isfinite(qn)): bad=True; break
        vmax = max(vmax, np.abs(qn-q).max()/0.01)
        lim = max(lim, (kin.lower-qn).max(), (qn-kin.upper).max())
        q = qn
    T0 = kin.fk(q0); T1 = kin.fk(q)
    print(f'{name:20s} nan={bad} vpk={vmax:.3f} limexc={lim:.2e} dq={np.round(q-q0,3)} dp={np.round(T1[:3,3]-T0[:3,3],3)}')
# NaN twist input
s = mod.make_solver(kin, 0.01); s.reset(np.zeros(6))
try:
    qn = s.step(np.zeros(6), np.array([np.nan,0,0,0,0,0])); print('nan twist ->', qn)
    qn2 = s.step(qn, np.zeros(6)); print('next after nan twist ->', qn2, 'qd', s.qd, 'pt', s.pt)
except Exception as e: print('nan twist raised', e)
# determinism
def runseq(seed):
    s = mod.make_solver(kin, 0.01); q = np.array([0,-1.7,0.969,0,0.03,0.]); s.reset(q.copy())
    r = np.random.default_rng(seed)
    out=[]
    for k in range(500):
        tw = r.uniform(-1,1,6)*np.r_[.15,.15,.15,.5,.5,.5]
        q = s.step(q.copy(), tw); out.append(q)
    return np.array(out)
a = runseq(3); b = runseq(3)
print('determinism max diff', np.abs(a-b).max())
# reset reuse: same solver object reset twice gives same result
s = mod.make_solver(kin, 0.01)
def seq(s):
    q = np.zeros(6); s.reset(q.copy()); out=[]
    for k in range(200): q = s.step(q.copy(), np.r_[0,0,0,0.5*lost_wrist(np.zeros(6))]); out.append(q)
    return np.array(out)
x1 = seq(s); x2 = seq(s); print('reset reuse diff', np.abs(x1-x2).max(), ' (hidden _wsg state carry?)')
