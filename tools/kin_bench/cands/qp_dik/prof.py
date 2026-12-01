import sys, os, time, cProfile, pstats
import numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'cands/qp_dik')
import run, scenarios
from kin import ArmKin
kin = ArmKin(); mod = run.load_solver(sys.argv[1])
sc = scenarios.build(kin)
cProfile.run("run.run_scenario(mod, kin, sc['random_joystick'], {})", '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/cands/qp_dik/prof.out')
p = pstats.Stats('/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/cands/qp_dik/prof.out'); p.sort_stats('tottime').print_stats(18)
