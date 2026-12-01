"""Probe: why does random_holdout_boot stall? per-segment command, q at segment start, which joints sit on limits."""
import numpy as np
from vtools import *
import scenarios
kin = ArmKin(); mod = load()
segs = scenarios.random_segs(99, 30.0, 1.0)
T = traced(mod, kin, [0.0]*6, segs)
S = seg_summary(T, kin)
i0 = 0
for k, (d, v, w) in enumerate(segs):
    n = int(round(d / 0.01))
    qs = T['q'][i0]; qe = T['q'][i0 + n]
    atl = [j+1 for j in range(6) if min(qs[j]-kin.lower[j], kin.upper[j]-qs[j]) < 0.02]
    sg = S[k] if k < len(S) else None
    print(f'seg{k:2d} d={d:.2f} v={np.round(v,3).tolist()} w={np.round(w,3).tolist()} prog={sg["prog"] if sg and sg["prog"] is not None else float("nan"):.3f} off={sg["off"] if sg and sg["off"] is not None else float("nan"):.3f}  q_start={np.round(qs,2).tolist()} at_limit(J)={atl} J5={qs[4]:+.3f}')
    i0 += n
