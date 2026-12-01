import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace import trace, kin
from scenarios import V, W, READY, _segs
X,Y,Z=np.eye(3); O=np.zeros(3)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
trace(os.path.join(ROOT,'cands/fwd_dynamics/solver.py'), dict(q0=READY, segs=_segs((6.0,V*X,O),(6.0,-V*X,O),(0.5,O,O))), 25, 6.0, 12.5)
