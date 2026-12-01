import json, os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TRAP = os.path.dirname(HERE)
sys.path.insert(0, TRAP)
import trapfind as tf, run as benchrun
from kin import ArmKin
db = json.load(open(os.path.join(TRAP, 'cases.json')))
kin = ArmKin(); mod = benchrun.load_solver(os.path.join(os.path.dirname(TRAP), 'cands/qp_dik/solver.py'))
for cid in map(int, sys.argv[1:]):
    c = [x for x in db['cases'] if x['id'] == cid][0]
    q = np.array(db['configs'][c['cfg']]['q0'])
    S = mod.make_solver(kin, .01); S.reset(q)
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    R, pe, z, pj = S.fk.frames(q); J = S.fk.jac(pe, z, pj)
    xd = tgt
    wc = pj[4]; v_wc = xd[:3] - np.cross(xd[3:], pe - wc)
    Ja = np.cross(z[:3], wc - pj[:3]).T
    qa = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(3), v_wc)
    ww = xd[3:] - J[3:, :3] @ qa
    a4, a5 = z[3], z[4]; nn = np.cross(a4, a5); nn /= np.linalg.norm(nn)
    al, be = ww @ a5, ww @ nn
    f1 = float((S.Wm * (J[:, 3] - J[:, 5])) @ (S.Wm * xd))
    d1 = math.atan2(be, al); d2 = d1 - math.pi if d1 > 0 else d1 + math.pi
    m = S.sw_margin
    dmin = max(S.lo[3] + m - q[3], q[5] - (S.hi[5] - m)); dmax = min(S.hi[3] - m - q[3], q[5] - (S.lo[5] + m))
    print(f'case {cid} {c["cmd"]} q4={q[3]:.2f} q5={q[4]:.3f} q6={q[5]:.2f} al={al:.3f} be={be:.3f} f1={f1:+.4f} d1={d1:+.2f} d2={d2:+.2f} dmin={dmin:+.2f} dmax={dmax:+.2f}')
    for dd in (d1, d2):
        dc = min(max(dd, dmin), dmax) if dmin <= dmax else 0.0
        print(f'   dd={dd:+.2f} dc={dc:+.2f} cos={math.cos(dd-dc):.2f} travel={abs(dc):.2f} f1agree={dc*f1>0}')
