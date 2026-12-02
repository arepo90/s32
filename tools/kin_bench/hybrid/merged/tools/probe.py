"""Fast targeted probe. usage: probe.py solver.py '{params}' [ids.json]
prints j6 creep, big_yaw, slow_fine, boot_yaw, and trap progress over a case-id list."""
import sys, os, json
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates
from kin import ArmKin
import run as benchrun
kin = ArmKin()
m = gates.load(sys.argv[1])
p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
out = {}
if 'notrap_only' not in os.environ:
    hs = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
    for n in os.environ.get('SC', 'big_yaw,slow_fine').split(','):
        if n:
            out[n] = round(benchrun.run_scenario(m, kin, hs[n], p)['progress'], 3)
    a6 = kin.R_world_base @ kin.frames(gates.READY)[1][5]
    Q, C = gates.episode(m, kin, gates.READY, [(10.0, gates.O, gates.WR * a6)], p)
    hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
    out['j6'] = 0.0 if hit is None else round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3])), 4)
if len(sys.argv) > 3:
    ids = json.load(open(sys.argv[3]))
    db = json.load(open(os.path.join(ROOT, 'trap/cases.json')))
    cf, C = db['configs'], {c['id']: c for c in db['cases']}
    pr = []
    for i in ids:
        c = C[i]
        sc = dict(q0=cf[c['cfg']]['q0'], segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])),
                                               (0.7, np.array(c['v_world']), np.array(c['w_world']))])
        pr.append(benchrun.run_scenario(m, kin, sc, p)['progress'])
    pr = np.array(pr)
    out['trap_n'] = len(ids); out['trap_lt015'] = int((pr < 0.15).sum()); out['trap_mean'] = round(float(pr.mean()), 3)
    if os.environ.get('V'):
        out['each'] = {i: round(float(x), 3) for i, x in zip(ids, pr)}
print(json.dumps(p), out, flush=True)
