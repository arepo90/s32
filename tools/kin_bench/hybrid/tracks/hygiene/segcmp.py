"""per-segment progress/off: stop on vs off. usage: segcmp.py solver.py scenario [params_on]"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, scenarios as S, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1])
vs = S.build(kin); hs = G._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py')).build(kin)
sc = vs.get(sys.argv[2]) or hs.get(sys.argv[2])
pon = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
a = R.run_scenario(mod, kin, sc, {'stop_creep': False}); b = R.run_scenario(mod, kin, sc, pon)
print('off-run', round(a['progress'],3), round(a['off'],3), round(a['stuck'],3), ' on-run', round(b['progress'],3), round(b['off'],3), round(b['stuck'],3))
t = 0.0
rows = []
for sa, sb, sg in zip(a['segments'], b['segments'], sc['segs']):
    if sa['progress'] is not None and abs(sa["progress"] - sb["progress"]) > float(os.environ.get("SEGTOL", "0.05")):
        rows.append((t, sg[0], np.round(sg[1], 2), np.round(sg[2], 2), round(sa['progress'], 2), round(sa['off'], 2), round(sb['progress'], 2), round(sb['off'], 2)))
    t += sg[0]
for r in rows: print('t=%.1f dur=%.1f v=%s w=%s | base prog %.2f off %.2f | stop prog %.2f off %.2f' % r)
