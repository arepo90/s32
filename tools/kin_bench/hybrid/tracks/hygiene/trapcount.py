"""Count how many of the trap cases in a trap json stay traps (progress<0.15) under params. usage: trapcount.py solver.py trap.json '<params>'"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[3])
C = json.load(open(os.path.join(ROOT, 'trap', 'cases.json'))); cfgs = C['configs']; byid = {c['id']: c for c in C['cases']}
d = json.load(open(sys.argv[2])); n = 0
for r in d['results']:
    if r['trap']:
        c = byid[r['id']]; v, w = np.array(c['v_world']), np.array(c['w_world'])
        p = R.run_scenario(mod, kin, dict(q0=cfgs[c['cfg']]['q0'], segs=[(0.3, v, w), (0.7, v, w)]), params)['progress']
        n += p < 0.15
print(sys.argv[3], 'traps among the listed cases:', n)
