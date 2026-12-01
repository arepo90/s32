"""Probe A: determinism, exact-singular inputs, degenerate twists, chatter J4 trace."""
import numpy as np, math, json
from vtools import *
kin = ArmKin(); mod = load()
Rw = kin.R_world_base
lo, hi = kin.lower, kin.upper

# --- 1. determinism: same scenario twice, and a solver reused after reset
import scenarios
scs = scenarios.build(kin)
for name in ('wrist_lost_dir_exact', 'boot_zero', 'random_joystick_fast'):
    sc = scs[name]
    A = traced(mod, kin, sc['q0'], sc['segs']); B = traced(mod, kin, sc['q0'], sc['segs'])
    print('determinism', name, 'max |dq| between runs =', float(np.abs(A['q'] - B['q']).max()))
# reset reuse: run a scenario, reset, rerun on same object
s = mod.make_solver(kin, 0.01)
def run_obj(s, q0, segs):
    q = np.array(q0, float); s.reset(q.copy()); out=[q.copy()]
    for d, v, w in segs:
        tw = np.concatenate([Rw.T @ v, Rw.T @ w])
        for _ in range(int(round(d/0.01))):
            q = s.step(q.copy(), tw); out.append(q.copy())
    return np.array(out)
sc = scs['random_joystick']
segs = sc['segs'][:12]
a1 = run_obj(s, sc['q0'], segs); a2 = run_obj(s, sc['q0'], segs)
print('reset-reuse max |dq| =', float(np.abs(a1 - a2).max()))

# --- 2. exact singular configs x lost / degenerate twists (base frame, unramped single steps then 2 s)
def lost_axis(q):
    z = kin.frames(np.asarray(q, float))[1]
    c = np.cross(z[3], z[4]); return c / np.linalg.norm(c)
cfgs = {
 'boot0': [0.0]*6,
 'J5=0,J4=+90': [0.0, -1.7, 0.969, math.pi/2, 0.0, 0.0],
 'J5=0,J4=+90,J6=+90': [0.0, -1.7, 0.969, math.pi/2, 0.0, math.pi/2],
 'J5=0,J4=-90,J6=+90': [0.0, -1.7, 0.969, -math.pi/2, 0.0, math.pi/2],
 'stretch+J5=0': [0.0, -2.3, 2.9727, 0.0, 0.0, 0.0],
 'stretch exact phi': [0.0, -2.3, 2.97289, 0.0, 0.0, 0.0],
 'all upper': list(hi), 'all lower': list(lo),
 'q3=0,J5=0': [0.5, -1.0, 0.0, 0.3, 0.0, -0.3],
}
res = {}
for nm, q0 in cfgs.items():
    la = lost_axis(q0)
    J = kin.jacobian(np.array(q0, float))
    U, S, Vt = np.linalg.svd(WT @ J)
    nul = U[:, -1]  # least-achievable weighted twist direction
    twists = {
      'lost_rot': np.r_[0, 0, 0, 0.5 * la],
      'neg_lost_rot': np.r_[0, 0, 0, -0.5 * la],
      'svd_min_dir': np.linalg.solve(WT, 0.15 * nul / np.linalg.norm(nul[:3] + 1e-30) if False else 0.15 * nul),
      'tiny_1e-10': np.r_[1e-10, 0, 0, 0, 0, 0],
      'tiny_1e-6': np.r_[1e-6, 0, 0, 0, 0, 0],
      'huge_10x': np.r_[1.5, -1.5, 1.5, 5, 5, -5],
    }
    for tn, tw in twists.items():
        s = mod.make_solver(kin, 0.01); q = np.array(q0, float); s.reset(q.copy())
        ok = True; qs=[q.copy()]
        for k in range(200):
            qn = np.asarray(s.step(q.copy(), tw.copy()), float)
            if not np.all(np.isfinite(qn)): ok = False; break
            qs.append(qn.copy()); q = qn
        qs = np.array(qs); qd = np.diff(qs, axis=0) / 0.01
        lv = int(np.sum(np.any((qs < lo - 1e-6) | (qs > hi + 1e-6), axis=1)))
        T0 = kin.fk(qs[0]); T1 = kin.fk(qs[-1])
        x = np.r_[T1[:3,3]-T0[:3,3], rot_log(T1[:3,:3]@T0[:3,:3].T)]
        wx, wc = WT @ x, WT @ tw * 2.0
        al = float(wx @ wc / max(np.linalg.norm(wc),1e-30)); offv = float(np.linalg.norm(wx - al * wc / max(np.linalg.norm(wc),1e-30)))
        res[(nm, tn)] = (ok, lv, float(np.abs(qd).max()), al / max(np.linalg.norm(wc),1e-30), offv / max(np.linalg.norm(wc),1e-30))
        print(f'{nm:22s} {tn:14s} finite={ok} limviol={lv} qd_pk={np.abs(qd).max():.3f} net_prog={res[(nm,tn)][3]:+.3f} net_off={res[(nm,tn)][4]:.3f}')

# --- 3. chatter_wrist J4 trace
import importlib.util, sys
spec = importlib.util.spec_from_file_location('ho', os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
ho = importlib.util.module_from_spec(spec); spec.loader.exec_module(ho)
H = ho.build(kin)
T = traced(mod, kin, H['chatter_wrist']['q0'], H['chatter_wrist']['segs'])
q = T['q']
print('chatter: J4 every 0.1 s:', np.round(q[::10, 3], 2).tolist())
print('chatter: J6 every 0.1 s:', np.round(q[::10, 5], 2).tolist())
print('chatter: J5 every 0.1 s:', np.round(q[::10, 4], 3).tolist())
# count J4 velocity sign reversals
v4 = T['qd'][:, 3]; sgn = np.sign(v4[np.abs(v4) > 0.05])
print('chatter: J4 direction reversals =', int(np.sum(sgn[1:] != sgn[:-1])), ' J4 total travel =', float(np.abs(np.diff(q[:,3])).sum()))
