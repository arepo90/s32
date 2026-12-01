"""Per-segment trace of random_holdout_boot. usage: trace_boot.py solver.py [params-json] [--ticks seg]"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, ROOT + '/bench'); sys.path.insert(0, ROOT + '/holdout')
import run
from kin import ArmKin, rot_log
import holdout_scenarios as H
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
params = json.loads(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else {}
tick_seg = int(sys.argv[sys.argv.index('--ticks') + 1]) if '--ticks' in sys.argv else -1
scen = sys.argv[sys.argv.index('--sc') + 1] if '--sc' in sys.argv else 'random_holdout_boot'
sc = H.build(kin)[scen]
if '--seed' in sys.argv:
    import scenarios
    sc = dict(q0=[0.0]*6, segs=scenarios.random_segs(int(sys.argv[sys.argv.index('--seed') + 1]), 30.0, 1.0))
s = mod.make_solver(kin, 0.01, **params); q = np.array(sc['q0'], float); s.reset(q.copy())
Rw = kin.R_world_base; cmd = np.zeros(6); WT = np.array([1, 1, 1, .25, .25, .25])
TA = TC = TO = 0
for si, (dur, vw, ww) in enumerate(sc['segs']):
    tgt = np.concatenate([Rw.T @ vw, Rw.T @ ww])
    al = of = cm = 0; acts = {}; sl = []; sa = []; gates = 0; q_start = q.copy()
    for k in range(int(round(dur / 0.01))):
        cmd = np.concatenate([run.ramp(cmd[:3], tgt[:3], 1.5), run.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = WT * np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01]); wc = WT * cmd
        nc = np.linalg.norm(wc)
        a = 0
        if nc > .01:
            a = xa @ wc / nc; al += a * .01; of += np.linalg.norm(xa - a * wc / nc) * .01; cm += nc * .01
        i = getattr(s, 'info', {}) or {}
        sl.append(i.get('s_l', 1)); sa.append(i.get('s_a', 1)); gates += i.get('gate', 0) > 0
        for a_ in i.get('act', []): acts[int(a_)] = acts.get(int(a_), 0) + 1
        if si == tick_seg:
            print(f'  k{k:3d} q {np.round(qn,3)} qd {np.round((qn-q)/.01,2)} prog {a/max(nc,1e-9):.2f} sl {i.get("s_l",1):.2f} sa {i.get("s_a",1):.2f} u {i.get("u",0):.2f} act {i.get("act",[])} bt {i.get("boot",0):.2f}')
        q = qn
    TA += al; TC += cm; TO += of
    pin = [j for j in range(6) if min(q[j] - kin.lower[j], kin.upper[j] - q[j]) < 0.02]
    print(f'{si:2d} lost {cm-al:.3f} d{dur:.2f} v{np.round(vw/0.15,2)} w{np.round(ww/0.5,2)} prog {al/max(cm,1e-9):.3f} off {of/max(cm,1e-9):.3f} cmd {cm:.3f} '
          f'sl {np.mean(sl):.2f} sa {np.mean(sa):.2f} gate {gates} act {dict(sorted(acts.items()))} pin {pin} q {np.round(q,2)}')
print(f'TOTAL progress {TA/TC:.3f} off {TO/TC:.3f}')
