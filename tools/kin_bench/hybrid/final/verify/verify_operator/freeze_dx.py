"""Diagnose freezes (>= 0.5 s of stuck ticks with a held stick) in a node-emulated random session.

  python3 freeze_dx.py <boot|ready> <seed> [dur] [params-json]
For each freeze: time, world command, q, solver diag at the freeze start (pinned joints, resp, stop factor,
unwanted ratio u, boot level), and counterfactuals from the same q with the same command held 1 s:
base qp_dik, merged with stop_creep off. Progress / off / max joint travel of each counterfactual."""
import json
import sys

import numpy as np

sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns  # noqa: E402

q0n, seed = sys.argv[1], int(sys.argv[2])
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
kin = ns.ArmKin()
M = ns.load(ns.MERGED, 'merged')
B = ns.load(ns.BASE, 'base')
q0 = np.zeros(6) if q0n == 'boot' else np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
segs = ns.random_segs(seed, dur, 1.0)

node = ns.Node(M, kin, q0, params)
Q, TW, MODE, TGT, DG = [node.q.copy()], [], [], [], []
for d, v, w in segs:
    tgt = np.concatenate([v, w])
    for _ in range(int(round(d / ns.DT))):
        q, tw, mode = node.tick(tgt)
        Q.append(q.copy())
        TW.append(np.zeros(6) if tw is None else tw)
        MODE.append(mode)
        TGT.append(tgt)
        s = node.s
        DG.append(dict(pin=list(getattr(s, '_pin', [])), resp=round(float(getattr(s, '_resp', 0.0)), 3),
                       fstop=round(float(getattr(s, '_fstop', 1.0)), 4), u=round(float(s.diag.get('u', 0.0)), 3),
                       boot=round(float(s.diag.get('boot', 0.0)), 3), cb=round(float(getattr(s, 'cb_acc', 0.0)), 4),
                       s_l=round(float(s.diag.get('s_l', 1)), 3), s_a=round(float(s.diag.get('s_a', 1)), 3)))
Q = np.array(Q)
stuck = []
for k in range(len(TW)):
    wc = ns.WT * TW[k] * ns.DT
    nc = np.linalg.norm(wc)
    if MODE[k] == 'active' and nc > 0.01 * ns.DT:
        x = ns.WT * ns.tool_delta(kin, Q[k], Q[k + 1])
        stuck.append(float(x @ wc) / nc / nc < 0.1)
    else:
        stuck.append(False)
runs, k = [], 0
while k < len(stuck):
    if stuck[k]:
        j = k
        while j < len(stuck) and stuck[j]:
            j += 1
        if j - k >= 50:
            runs.append((k, j))
        k = j
    else:
        k += 1


def cf(mod, q, tgt, p):
    r = ns.drive(mod, kin, q, [(1.0, tgt[:3], tgt[3:])], p)
    m = ns.analyse(kin, r)
    return dict(progress=round(m['progress'], 3), off=round(m['off'], 3),
                jtravel=round(float(np.sum(np.abs(r['Q'][-1] - r['Q'][0]))), 3))


for a, b in runs:
    tgt = TGT[a]
    q = Q[a]
    print(json.dumps(dict(seed=seed, t=round(a * ns.DT, 2), len_s=round((b - a) * ns.DT, 2),
                          cmd_world=[round(float(x), 3) for x in tgt], q=[round(float(x), 3) for x in q],
                          diag=DG[a + 5 if a + 5 < b else a],
                          cf_base=cf(B, q, tgt, {}), cf_nostop=cf(M, q, tgt, dict(params, stop_creep=False)),
                          cf_merged=cf(M, q, tgt, params))), flush=True)
