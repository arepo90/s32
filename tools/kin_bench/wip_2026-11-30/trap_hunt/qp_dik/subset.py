"""Evaluate solver_fix on the cases whose progress changed by >0.1 between orig and fix, for param variants."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TRAP = os.path.dirname(HERE)
sys.path.insert(0, TRAP)
import trapfind as tf, run as benchrun
from kin import ArmKin
A = {r['id']: r for r in json.load(open(os.path.join(TRAP, 'res_qp_dik.json')))['results']}
B = {r['id']: r for r in json.load(open(os.path.join(HERE, 'res_fix.json')))['results']}
ids = sorted(i for i in A if abs(B[i]['progress'] - A[i]['progress']) > 0.1)
db = json.load(open(os.path.join(TRAP, 'cases.json'))); cf = db['configs']; C = {c['id']: c for c in db['cases']}
kin = ArmKin(); mod = benchrun.load_solver(os.path.join(HERE, 'solver_fix.py'))
variants = json.loads(sys.argv[1])
for name, p in variants.items():
    pr, of = [], []
    for i in ids:
        c = C[i]
        sc = dict(q0=cf[c['cfg']]['q0'], segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])), (0.7, np.array(c['v_world']), np.array(c['w_world']))])
        r = benchrun.run_scenario(mod, kin, sc, p)
        pr.append(r['progress']); of.append(r['off'])
    pr = np.array(pr); a = np.array([A[i]['progress'] for i in ids])
    print(f'{name:28s} n={len(ids)} mean prog {pr.mean():.3f} (orig {a.mean():.3f}) off {np.mean(of):.3f} worse>0.1 vs orig {(pr < a - 0.1).sum()} better>0.1 {(pr > a + 0.1).sum()} stuck {(pr < 0.15).sum()} neg {(pr < -0.02).sum()}', flush=True)
