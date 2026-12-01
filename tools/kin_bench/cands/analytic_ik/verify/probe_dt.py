"""dt = 0.02 vs 0.01 on visible + holdout scenarios (own loop, same ramp rates, all-command weighting)."""
import numpy as np, importlib.util
from vtools import *
import scenarios
kin = ArmKin(); mod = load()
spec = importlib.util.spec_from_file_location('ho', os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
ho = importlib.util.module_from_spec(spec); spec.loader.exec_module(ho)
allsc = dict(scenarios.build(kin)); allsc.update({'HO_' + k: v for k, v in ho.build(kin).items()})
for n, sc in allsc.items():
    r = []
    for dt in (0.01, 0.02):
        T = traced(mod, kin, sc['q0'], sc['segs'], dt=dt, thresh=0.01)
        m = T['nc'] > 0.01
        cd = T['nc'][m].sum() * dt
        r.append((T['al'][m].sum() * dt / cd, T['off'][m].sum() * dt / cd, np.abs(T['qd']).max(), T['qdd'].max(), lim_viol(T, kin), T.get('nan', False)))
    print(f'{n:24s} dt=.01 prog/off={r[0][0]:.3f}/{r[0][1]:.3f} | dt=.02 prog/off={r[1][0]:.3f}/{r[1][1]:.3f} qd_pk={r[1][2]:.3f} qdd_pk={r[1][3]:.1f} limviol={r[1][4]} nan={r[1][5]}')
