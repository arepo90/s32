"""Per-tick trace of a scenario. usage: tr.py solver.py 'params' scenario k0 k1 every [forceT]"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates, scenarios
kin = gates.ArmKin(); mod = gates.load(sys.argv[1]); p = json.loads(sys.argv[2]); name = sys.argv[3]
k0, k1, ev = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); fT = int(sys.argv[7]) if len(sys.argv) > 7 else None
alt = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
scs = dict(scenarios.build(kin)); scs.update(alt.build(kin))
if name == 'boot_yaw':
    sc = dict(q0=[0.0]*6, segs=[(2.0, gates.O, gates.WR * gates.Z)])
elif name.startswith('fine'):
    _, s, ax = name.split(':'); s = float(s)
    vw = dict(ty=(s*gates.V*gates.Y, gates.O), rz=(gates.O, s*gates.WR*gates.Z), rx=(gates.O, s*gates.WR*gates.X), tz=(-s*gates.V*gates.Z, gates.O))[ax]
    sc = dict(q0=[0.0, -1.7, 0.969, 0.0, 0.02, 0.0], segs=[(1.5,) + vw])
else:
    sc = scs[name]
s = mod.make_solver(kin, 0.01, **p); q = np.array(sc['q0'], float); s.reset(q.copy())
cmd = np.zeros(6); Rw = kin.R_world_base; k = 0
for dur, v, w in sc['segs']:
    tgt = np.concatenate([Rw.T @ v, Rw.T @ w])
    for _ in range(int(round(dur / 0.01))):
        cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)])
        if fT is not None and k >= fT: s.sw_acc = 10.0
        qn = s.step(q.copy(), cmd.copy())
        if k0 <= k < k1 and (k - k0) % ev == 0:
            i = s.info
            m = gates.metrics(kin, np.array([q, qn]), np.array([cmd]))
            pr = m['progress']
            print(f"{k:4d} q {np.round(q,3)} qd {np.round((qn-q)/0.01,2)} pr {pr if pr is None else round(pr,2)} r {i.get('r_sw',0):+.3f} g {i.get('gate',0):.2f} nd {i.get('need',0):.2f} sa {i.get('s_a',0):.2f} sl {i.get('s_l',0):.2f} u {i.get('u',0):.2f}")
        q = qn; k += 1
