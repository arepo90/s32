"""P8: feature-flag ablation. For each flag (one at a time OFF) measure the targeted probes
(gates sub-probes) + a trap-id subset. usage: p8_ablate.py FLAG[,FLAG..] ... ('none' = all ON)
Output: one JSON line per config to p8_ablate.jsonl"""
import json
import os
import sys
import numpy as np
from common import load, kin, met, MERGED, gates, READY, O, X, Y, Z, V, WR
import run as benchrun

ROOT = gates.ROOT
mod = load(MERGED)
db = json.load(open(os.path.join(ROOT, 'trap/cases.json')))
CF, CS = db['configs'], {c['id']: c for c in db['cases']}
IDS = json.load(open(os.path.join(os.path.dirname(__file__), 'trap_subset.json')))
hs = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
vs = gates.scenarios.build(kin)


def probes(p):
    out = {}
    for n in ('boot_zero', 'elbow_stretch', 'shoulder_pass', 'joint_limit_roll', 'wrist_lost_dir',
              'wrist_lost_dir_exact', 'random_joystick_fast'):
        out['v.' + n] = round(benchrun.run_scenario(mod, kin, vs[n], p)['progress'], 3)
    for n in ('big_yaw', 'slow_fine', 'stretch_wrist_combo', 'random_holdout_boot', 'chatter_wrist',
              'reverse_at_boundary'):
        out['h.' + n] = round(benchrun.run_scenario(mod, kin, hs[n], p)['progress'], 3)
    q0 = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0])
    wh, pr = [], []
    for s in (0.01, 0.03, 0.10):
        for v, w in ((s * V * Y, O), (O, s * WR * Z), (O, s * WR * X), (-s * V * Z, O)):
            Q, C = gates.episode(mod, kin, q0, [(1.5, v, w)], p)
            m = met(Q, C)
            wh.append(m['whip'])
            pr.append(m['progress'])
    out['fine.whip_max'] = round(max(wh), 1)
    out['fine.prog_min'] = round(min(pr), 3)
    a6 = kin.R_world_base @ kin.frames(READY)[1][5]
    Q, C = gates.episode(mod, kin, READY, [(10.0, O, WR * a6)], p)
    hit = next((k for k in range(len(Q)) if abs(Q[k][5]) > kin.upper[5] - 0.01), None)
    out['j6'] = 0.0 if hit is None else round(float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[hit])[:3, 3])), 4)
    qs = np.array([0.0, -0.682207, 1.34, 0.0, 0.0, 0.0])
    Q, C = gates.episode(mod, kin, qs, [(1.5, V * Y, O), (1.5, -V * Y, O)], p)
    out['shoulder_wrist'] = round(met(Q, C)['progress'], 3)
    q0 = READY.copy()
    q0[2] = kin.upper[2] + 0.05
    Q, C = gates.episode(mod, kin, q0, [(1.0, V * Z, O)], p)
    out['oor_jump'] = round(float(np.max(np.abs(np.diff(Q, axis=0)))), 4)
    pr = {}
    for i in IDS:
        c = CS[i]
        sc = dict(q0=CF[c['cfg']]['q0'], segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])),
                                               (0.7, np.array(c['v_world']), np.array(c['w_world']))])
        pr[i] = round(benchrun.run_scenario(mod, kin, sc, p)['progress'], 3)
    a = np.array(list(pr.values()))
    out['trap_mean'] = round(float(a.mean()), 4)
    out['trap_lt015'] = int((a < 0.15).sum())
    out['trap_each'] = pr
    return out


for arg in sys.argv[1:]:
    p = {} if arg == 'none' else {f: False for f in arg.split(',')}
    r = probes(p)
    print(arg, {k: v for k, v in r.items() if k != 'trap_each'}, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p8_ablate.jsonl'), 'a') as f:
        f.write(json.dumps(dict(flags=arg, **r)) + '\n')
