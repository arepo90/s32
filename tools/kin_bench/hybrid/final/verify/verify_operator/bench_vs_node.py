"""Same random boot sessions scored two ways: bench/run.py (no reset on release) vs node emulation (reset after settle).
python3 bench_vs_node.py <merged|base> <seed0> <n> [dur]"""
import json, sys
import numpy as np
sys.path.insert(0, '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/final/verify/verify_operator')
import nodesim as ns
import run as bench_run
which, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dur = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
kin = ns.ArmKin(); mod = ns.load(ns.MERGED if which == 'merged' else ns.BASE, which)
seeds = list(range(s0, s0 + n)) + [99]
for seed in seeds:
    segs = ns.random_segs(seed, 30.0 if seed == 99 else dur, 1.0)
    rb = bench_run.run_scenario(mod, kin, dict(q0=[0.0] * 6, segs=segs), {})
    mn = ns.analyse(kin, ns.drive(mod, kin, np.zeros(6), segs))
    print(json.dumps(dict(which=which, seed=seed, bench=round(rb['progress'], 3), bench_stuck=round(rb['stuck'], 3),
                          node=round(mn['progress'], 3), node_stuck=round(mn['stuck'], 3))), flush=True)
