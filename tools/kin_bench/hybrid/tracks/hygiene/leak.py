import os, sys, tracemalloc
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
import gates as G
kin = G.ArmKin(); mod = G.load(sys.argv[1]); info = len(sys.argv) > 2
rng = np.random.default_rng(3)
s = mod.make_solver(kin, G.DT); q = np.array(G.READY, float); s.reset(q.copy())
tracemalloc.start(10)
for t in range(5000):
    if t % 150 == 0: tgt = np.concatenate([rng.uniform(-1, 1, 3) * G.V, rng.uniform(-1, 1, 3) * G.WR]) * (rng.random() > 0.2)
    q = np.asarray(s.step(q.copy(), tgt), float)
    if info and callable(getattr(s, 'info', None)): s.info()
    if t == 1000: s0 = tracemalloc.take_snapshot()
s1 = tracemalloc.take_snapshot()
for st in s1.compare_to(s0, 'traceback')[:3]:
    print(st.size_diff, st.count_diff); print('\n'.join(st.traceback.format()[-8:]))
