# Paused work (2026-11-30), resumed and finished 2026-12-01

## Hybrid build: DONE
The qp_dik hybrid build was resumed on 2026-12-01 and finished.
- It ran four graft tracks, a merge, three adversarial verifiers and a fix round.
- The result is the package's default solver, `src/arm_servo/arm_servo/solvers/qp_hybrid.py`.
- All of its outputs moved to `tools/kin_bench/hybrid/`:
  - `final/`: the solver, NOTES.md with every flag, and the gate card;
  - `merged/`;
  - `tracks/`, which replaces this folder's old `hybrid_tracks/`;
  - `verify/`.
- The results and the three gates it still fails (each a conflict with another gate) are in `~/s32/README.md` §6.4.

## Stuck-pose hunt: stopped, not resumed
`trapfind.py` ran on 8 solvers. The summaries are in `trap_hunt/res_*.log`, and per-solver root-cause notes are in `trap_hunt/<solver>/`. The final `stuck_report.md` was never written.

The hybrid's merge used the qp_dik findings from the hunt: the elbow crossing gate came from `trap_hunt/qp_dik/`. The adopted solver has 0 strict traps. To resume the hunt, run `tools/kin_bench/trap/trapfind.py` on `hybrid/final/solver.py` and compare it with `trap_hunt/res_qp_dik.log`.

## Note for the firmware work
Memory from another session records an S32K344 **Ethernet** link: project `s32k344_eth`, board at 192.168.100.2:5000. The planned `arm_bridge` (README §8.3) could use that instead of USB serial. Check with the user before designing it.
