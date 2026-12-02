"""Step() timing on the slowest trap cases (repeated) and a 60 s random stick, merged vs base. usage: p13_timing.py"""
import json, os, time
import numpy as np
from common import load, kin, gates, MERGED, BASE
import scenarios
db = json.load(open(os.path.join(gates.ROOT, 'trap/cases.json'))); CF, CS = db['configs'], {c['id']: c for c in db['cases']}
for tag, path in (('merged', MERGED), ('base', BASE)):
    mod = load(path); T = []
    for i in (2023, 2427, 2000, 2425, 2413, 2162) * 5:
        c = CS[i]; q = np.array(CF[c['cfg']]['q0']); s = mod.make_solver(kin, 0.01); s.reset(q.copy())
        tgt = np.concatenate([kin.R_world_base.T @ np.array(c['v_world']), kin.R_world_base.T @ np.array(c['w_world'])]); cmd = np.zeros(6)
        for _ in range(100):
            cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)])
            t0 = time.perf_counter(); q = s.step(q.copy(), cmd.copy()); T.append(time.perf_counter() - t0)
    T = np.array(T) * 1e3
    print(tag, 'slow-case ticks n=%d median %.2f p99 %.2f max %.2f ms' % (len(T), np.median(T), np.percentile(T, 99), T.max()), flush=True)
