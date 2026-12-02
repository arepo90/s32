"""Group ablation + 3 s displacement for given trap ids. usage: case_groups.py ids"""
import json, os, sys
import numpy as np
from common import load, kin, MERGED, BASE, gates, met, tool_p
import run as benchrun
db = json.load(open(os.path.join(gates.ROOT, 'trap/cases.json')))
CF, CS = db['configs'], {c['id']: c for c in db['cases']}
W = ['sw_prop', 'sw_branch', 'sw_couple']
E = ['elbow_urdf', 'elbow_probe', 'elbow_recentre', 'sh_escape', 'sh_j1hold']
H = ['stop_creep', 'pin_probe', 'hygiene']
G = {'all_on': [], 'wrist_off': W, 'elbow_off': E, 'boot_off': ['boot_unfold'], 'hyg_off': H,
     'merge_off': ['creep_budget', 'elbow_cross'], 'sh+bu_off': ['sh_escape', 'boot_unfold'],
     'all_off': W + E + H + ['boot_unfold', 'creep_budget', 'elbow_cross']}
m, b = load(MERGED), load(BASE)
for i in [int(x) for x in sys.argv[1].split(',')]:
    c = CS[i]
    q0 = np.array(CF[c['cfg']]['q0'])
    v, w = np.array(c['v_world']), np.array(c['w_world'])
    out = []
    for name, mod, p in [('base', b, {})] + [(k, m, {f: False for f in fl}) for k, fl in G.items()]:
        x = benchrun.run_scenario(mod, kin, dict(q0=q0, segs=[(0.3, v, w), (0.7, v, w)]), p)
        Q, C = gates.episode(mod, kin, q0, [(3.0, v, w), (0.5, 0 * v, 0 * w)], p)
        mm = met(Q, C)
        disp = float(np.linalg.norm(tool_p(Q[-1]) - tool_p(Q[0])))
        out.append(f"{name}={x['progress']:.3f}/{x['off']:.2f} [3s p{mm['progress']:.2f} off{mm['off']:.2f} d{disp*100:.1f}cm]")
    print(i, c['cmd'], c['cat'], c['label_strict'], '\n   ' + '\n   '.join(out), flush=True)
