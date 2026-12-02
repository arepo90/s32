"""final/solver.py with every [FINAL] flag off must equal merged/solver.py exactly (gate episodes + node resets).
   python3 equiv_final.py"""
import importlib.util, sys
import numpy as np
SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench')
from kin import ArmKin
import scenarios
OFF = dict(sw_gate_rise=0.0, cont_reset=False, cb_persist=False, stop_ss=False, stop_fall=0.0, sw_mref=0.5, bu_tau_s=0.0, elb_strict=False,
           bu_strict=False, sw_pin_band=False, sw_acc_cap=False)


def load(p, n):
    sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


k = ArmKin()
M = load(SP + '/hybrid/merged/solver.py', 'm')
F = load(SP + '/hybrid/final/solver.py', 'f')
scs = scenarios.build(k)
worst = 0.0
for name in ('nominal_translate', 'random_joystick', 'boot_zero', 'elbow_stretch', 'wrist_lost_dir', 'joint_limit_roll'):
    sc = scs[name]
    a, b = M.make_solver(k, 0.01), F.make_solver(k, 0.01, **OFF)
    qa = np.array(sc['q0'], float); qb = qa.copy(); a.reset(qa.copy()); b.reset(qb.copy())
    Rw = k.R_world_base; n = 0
    for seg in sc['segs']:
        dur, v, w = seg[0], np.asarray(seg[1], float), np.asarray(seg[2], float)
        tw = np.concatenate([Rw.T @ v, Rw.T @ w])
        for _ in range(int(round(dur / 0.01))):
            qa = a.step(qa, tw); qb = b.step(qb, tw); n += 1
            if n % 400 == 0:          # node-style reset mid-run
                a.reset(qa.copy()); b.reset(qb.copy())
    d = float(np.max(np.abs(qa - qb)))
    worst = max(worst, d)
    print(name, n, d)
print('max |dq|', worst)
