import sys, os, json, numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'cands/nlp_pose/verify')
sys.argv = [sys.argv[0]] + sys.argv[1:]
import probes_lib as P
from scenarios import V, W, READY, _segs
import scenarios, run
X, Y, Z = np.eye(3); O = np.zeros(3)
kin = P.kin
res = {}
# deadband: stick fraction sweep at READY (well-conditioned)
for frac in [0.02, 0.04, 0.05, 0.06, 0.08, 0.1]:
    rows = P.trace(READY, _segs((3.0, frac * V * X, O), (0.5, O, O)))
    p0 = kin.fk(np.asarray(READY))[:3, 3]; p1 = kin.fk(rows[-1]['q'])[:3, 3]
    res[f'lin_{frac}'] = dict(disp_mm=round(1e3 * float(np.linalg.norm(p1 - p0)), 2), ideal_mm=round(1e3 * frac * V * 3.0, 2))
    rows = P.trace(READY, _segs((3.0, O, frac * W * Z), (0.5, O, O)))
    R0 = kin.fk(np.asarray(READY))[:3, :3]; R1 = kin.fk(rows[-1]['q'])[:3, :3]
    res[f'ang_{frac}'] = dict(rot_deg=round(float(np.degrees(np.linalg.norm(P.rot_log(R1 @ R0.T)))), 2), ideal_deg=round(float(np.degrees(frac * W * 3.0)), 2))
    print(frac, res[f'lin_{frac}'], res[f'ang_{frac}'])
# exact wrist singular, FULL +x translation and +z: does J4 swing for a feasible translation?
WR8 = [0.0, -1.7, 0.969, 0.8, 0.0, 0.0]
for nm, v in [('x', X), ('y', Y), ('z', Z)]:
    rows = P.trace(WR8, _segs((1.0, V * v, O), (0.5, O, O)))
    d = P.summarize(rows); d['J4_travel'] = round(float(rows[-1]['q'][3] - 0.8), 3); d['J6_travel'] = round(float(rows[-1]['q'][5]), 3)
    res[f'wrist_exact_full_{nm}'] = d; print('wrist exact full', nm, json.dumps(d))
json.dump(res, open('cands/nlp_pose/verify/probes2_out.json', 'w'), indent=1)
