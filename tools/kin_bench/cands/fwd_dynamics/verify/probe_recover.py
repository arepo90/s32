import sys, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
from scenarios import V, W, READY, _segs
kin = ArmKin(); X,Y,Z=np.eye(3); O=np.zeros(3)
m = run.load_solver(os.path.join(ROOT,'cands/fwd_dynamics/solver.py'))
# after the flip: keep pulling in for 6 s, then try up/down/sideways
sc = dict(q0=READY, segs=_segs((6.0,V*X,O),(6.0,-V*X,O),(1.0,V*Z,O),(1.0,-V*Z,O),(1.0,V*Y,O),(2.0,-V*X,O),(0.5,O,O)))
r = run.run_scenario(m, kin, sc, {})
print('recover:', {k: round(r[k],3) for k in ['progress','off','stuck']}, [ (s['i'], round(s['progress'],3), round(s['off'],3)) for s in r['segments'] if s['progress'] is not None], r['q_final'])
