import sys, os, time, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin, rot_log
import run, scenarios
kin = ArmKin(); Rw = kin.R_world_base
m = run.load_solver(os.path.join(ROOT, 'cands/fwd_dynamics/solver.py'))
# repeated taps at boot: 0.1 s of 1e-4 stick (any axis) then 0.3 s release, x20
for axis in [np.r_[0,0,1.], np.r_[0,1.,0]]:
    s = m.make_solver(kin, 0.01); q = np.zeros(6); s.reset(q.copy())
    tw = np.r_[Rw.T@(axis*1e-4), 0,0,0]
    pos = []
    for tap in range(20):
        for k in range(10): q = s.step(q.copy(), tw)
        for k in range(30): q = s.step(q.copy(), np.zeros(6))
        pos.append(Rw@(kin.fk(q)[:3,3]-kin.fk(np.zeros(6))[:3,3]))
    print('taps axis', axis, 'cum EE disp after taps 1,5,20 (mm):', np.round(np.array(pos)[[0,4,19]]*1000,2), 'q', np.round(q,3))
# null motion after release mid-swing: joint motion during released period
qL = np.array([0,-1.7,0.969,0,0,0.])
z = kin.frames(qL)[1]; lost = np.cross(z[3],z[4]); lost/=np.linalg.norm(lost)
s = m.make_solver(kin, 0.01); q = qL.copy(); s.reset(q.copy())
for k in range(40): q = s.step(q.copy(), np.r_[0,0,0,0.5*lost])
qrel = q.copy(); jm = 0; mx=0
for k in range(300):
    qn = s.step(q.copy(), np.zeros(6)); jm += np.abs(qn-q).sum(); mx=max(mx,np.abs(qn-q).max()/0.01); q=qn
print('after release mid-swing: total joint travel %.4f rad, peak qd %.3f, q change' % (jm, mx), np.round(q-qrel,4))
# dt = 0.02 on the visible scenarios
run.DT = 0.02
scs = scenarios.build(kin)
print('--- dt=0.02 (visible scenarios, metrics recomputed at 0.02) ---')
for n, sc in scs.items():
    r = run.run_scenario(m, kin, sc, {})
    print(f'{n:22s} prog={r["progress"]:.3f} off={r["off"]:.3f} stuck={r["stuck"]:.3f} drift={r["drift"]:.4f} qd_pk={r["qd_pk"]:.3f} vv={r["vel_viol"]} qdd={r["qdd_pk"]:.2f} jerky={r["jerky"]} lim={r["lim_viol"]} nan={r["nan"]}')
run.DT = 0.01
