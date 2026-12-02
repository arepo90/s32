"""Tick trace of one held-stick episode through the node emulation.

  python3 trace.py <merged|base> '<q0 json>' '<v_world json>' '<w_world json>' <T> [params-json] [every]
Prints every `every` ticks: t, q, tool motion of that window (weighted, cmd frame: along / off), diag."""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

which = sys.argv[1]
q0 = np.array(json.loads(sys.argv[2]), float)
v, w = np.array(json.loads(sys.argv[3]), float), np.array(json.loads(sys.argv[4]), float)
T = float(sys.argv[5])
params = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
every = int(sys.argv[7]) if len(sys.argv) > 7 else 10
kin = ns.ArmKin()
mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
node = ns.Node(mod, kin, q0, params)
tgt = np.concatenate([v, w])
qa = node.q.copy()
cd = al = of = 0.0
tot = np.zeros(6)
for k in range(int(round(T / ns.DT)) + 60):
    q_prev = node.q.copy()
    q, tw, mode = node.tick(tgt if k < T / ns.DT else np.zeros(6))
    x = ns.WT * ns.tool_delta(kin, q_prev, q)
    tot += ns.tool_delta(kin, q_prev, q)
    if tw is not None and np.any(tw):
        wc = ns.WT * tw * ns.DT
        nc = np.linalg.norm(wc)
        a = float(x @ wc) / nc
        cd += nc
        al += a
        of += float(np.linalg.norm(x - a * wc / nc))
    if (k + 1) % every == 0:
        d = node.s.diag if hasattr(node.s, 'diag') else getattr(node.s, 'info', {})
        d = d if isinstance(d, dict) else {}
        print(f't={(k + 1) * ns.DT:5.2f} {mode:6s} q={np.round(q, 3).tolist()} win along={al:.5f} off={of:.5f} cmd={cd:.5f} '
              + ' '.join(f'{kk}={float(d[kk]):.3g}' for kk in ('gate', 'r_sw', 'need', 's_l', 's_a', 'u', 'sh', 'boot') if kk in d)
              + f" fstop={getattr(node.s, '_fstop', 1.0):.3g} pin={getattr(node.s, '_pin', [])}")
        cd = al = of = 0.0
print('total tool motion world-ish (base frame) dp[m]=', np.round(tot[:3], 4).tolist(), 'drot[rad]=', np.round(tot[3:], 4).tolist())
print('dq total =', np.round(node.q - qa, 3).tolist())
