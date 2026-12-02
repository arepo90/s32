"""Per-case flag ablation on trapfind cases. usage: case_ablate.py id1,id2,...  -> progress/off per flag-off."""
import json, os, sys
import numpy as np
from common import load, kin, MERGED, BASE, gates
import run as benchrun
ROOT = gates.ROOT
db = json.load(open(os.path.join(ROOT, 'trap/cases.json')))
CF, CS = db['configs'], {c['id']: c for c in db['cases']}
FLAGS = ['sw_prop', 'sw_branch', 'sw_couple', 'elbow_urdf', 'elbow_probe', 'elbow_recentre', 'sh_escape',
         'sh_j1hold', 'boot_unfold', 'stop_creep', 'pin_probe', 'hygiene', 'creep_budget', 'elbow_cross']
m, b = load(MERGED), load(BASE)
for i in [int(x) for x in sys.argv[1].split(',')]:
    c = CS[i]
    sc = dict(q0=CF[c['cfg']]['q0'], segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])),
                                           (0.7, np.array(c['v_world']), np.array(c['w_world']))])
    def r(mod, p):
        x = benchrun.run_scenario(mod, kin, sc, p)
        return f"{x['progress']:.3f}/{x['off']:.2f}"
    out = [f'base={r(b, {})}', f'all={r(m, {})}'] + [f'-{f}={r(m, {f: False})}' for f in FLAGS]
    print(i, c['cmd'], ' '.join(out), flush=True)
