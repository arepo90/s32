# Paused work (2026-11-30, about 20:45)

The user asked to stop all work. Two multi-agent workflows were cancelled mid-run.
Everything that matters is saved in this folder.

## What is DONE and in use
- `src/arm_servo` runs and passed its end-to-end test. Default solver: `qp_dik`, the verified winner.
- Release gates live in `tools/kin_bench/hybrid/gates.py`.
- The baseline scorecards for qp_dik are `hybrid/base_qp_dik_quick.json` and `hybrid/base_qp_dik_full.json`.
  - With `--full`, qp_dik fails these gates: boot_random, boot_yaw.translation_m, fine.whip_max, fine.progress_min, j6_hold.creep_m, oor_q0, shoulder_wrist, and trap.strict_traps (1).
  - It has 8 spec traps, against 112 for the old null_escape interim solver.

## What was IN PROGRESS (partial, unverified)
1. **qp_dik hybrid build:** four tracks, each grafting fixes onto a copy of `cands/qp_dik/solver.py`. Their partial solvers and trace scripts are in `hybrid_tracks/<track>/`. Specs are in `report/kinematics_options.md` → "Recommended design".
   - `wrist`: grafts #3–5. Swing rate proportional to lost demand, non-local J4 branch, exact arm/wrist coupling.
   - `elbow`: graft #6. Branch safety at q3* = 2.97289, plus an escape probe for exact stretch and the exact shoulder axis.
   - `boot`: graft #7. Unfold from the q = 0 corner.
   - `hygiene`: grafts #2 and #8. Stop instead of creeping at a pinned joint, NaN and out-of-range-q handling, and `info()` diagnostics.

   No track had finished, so none of these files is verified. Before reusing a track's `solver.py`, run `gates.py` on it.
   The remaining plan was: merge the tracks → adversarial verify (operator / hardware / traps) → fix → adopt into `src/arm_servo`.
2. **Stuck-pose hunt:** `trapfind.py` ran on 8 solvers. Summaries are the `trap_hunt/res_*.log` files, and per-solver root-cause and fix work is in `trap_hunt/<solver>/`. The final `stuck_report.md` was never written.

## How to resume
- **Same Claude session:** the workflows can be resumed. Completed agents replay from cache; cancelled ones re-run.
  ```
  Workflow({scriptPath: "~/.claude/projects/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/workflows/scripts/qp-hybrid-build-wf_1add3fec-c16.js", resumeFromRunId: "wf_1add3fec-c16"})
  Workflow({scriptPath: "~/.claude/projects/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/workflows/scripts/stuck-pose-hunt-wf_c0b2d031-8a1.js", resumeFromRunId: "wf_c0b2d031-8a1"})
  ```
  The scripts expect the session scratchpad at `/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad`. If `/tmp` was wiped by a reboot, re-create it from `tools/kin_bench`: copy bench/, holdout/, report/, cands/, trap/ and hybrid/ back in, and copy `wip_2026-11-30/hybrid_tracks/*` to `hybrid/`.
- **New session:** start from `~/s32/README.md` §10 item 1, using this folder as input.

## Note for the firmware work
Memory from another session records an S32K344 **Ethernet** link: project `s32k344_eth`, board at 192.168.100.2:5000. The planned `arm_bridge` (README §8.3) could use that instead of USB serial. Check with the user before designing it.
