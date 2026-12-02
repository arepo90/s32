# qp_dik final: merged hybrid (m2) + fixes for the verified major findings

`solver.py` = `hybrid/merged/solver.py` (m2, md5 9f0343e2…) plus the `[FINAL]` changes below (`final.diff`).
Every change sits behind a make_solver flag. With every [FINAL] flag off,
`{"sw_gate_rise":0, "cont_reset":false, "cb_persist":false, "stop_ss":false, "stop_fall":0, "sw_mref":0.5,
"bu_tau_s":0, "elb_strict":false, "bu_strict":false, "sw_pin_band":false, "sw_acc_cap":false}`,
the solver equals m2 exactly. `tools/equiv_final.py` gives max |dq| = 0.0 on 6 visible scenarios with node-style resets.

The verifier scripts were copied to `verify/verify_{operator,hardware,traps}`, with the solver path pointed at
this file (their "merged" label now means *final*). Run them from those directories with
`nice -n 19 env OMP_NUM_THREADS=1 python3 -W ignore <script>`.

## What changed (new methods plus small hook points marked `[FINAL]`)

| Flag (default) | Tunables | Fix |
|---|---|---|
| `cont_reset` (on) | `cont_tol` 0.02 rad | When `reset(q0)` is called at the solver's own last output (the node's hold + reset, or a clamp resync), the long-memory state is kept: creep budget, lost-rotation integral `sw_acc`, unfold budget, elbow branch side. A fresh start still resets everything. |
| `cb_persist` (on) | `cb_tau` (existing) | A release no longer refills the creep budget; the budget only leaks. A fresh allowance is given only when a different joint or side becomes the pin. |
| `stop_fall` / `stop_latch` (0.1 s / 0.1 s) | `stop_ss` option, off | The graft-#2 stop gate rises at once. It is held for `stop_latch` after its last rise, then falls at dt/`stop_fall` per tick. This breaks the period-2 loop through qd_prev. `stop_ss=True` decides the stop on an accel-box-free solve instead. It is also loop-free but stops more often (boot sessions stuck 0.072 vs 0.054), so it is off. |
| `elb_strict` (on) | `elb_out_off` 0.15, `elb_pin_tol` 0.05, `v_cross` 0.3, `elb_wall` 0.01, `a_rearm` 20 | Elbow crossing gate:<br>- Hysteresis on the radial cosine (on above 0.3, off below 0.15).<br>- When gated off on the near branch, the band may be entered but q3* − 0.01 is a wall, braked at a_elb.<br>- Crossing is allowed only for a translation-dominant stick with J1 or J2 within 0.05 rad of a limit (the trap-1175 case), at J3 ≤ 0.3 rad/s.<br>- The far branch may always return to the canonical near branch.<br>- Re-arming anywhere brakes J3 at no more than a_rearm (20 rad/s², the accel box), so the rate never steps. |
| `bu_strict` (on) | `bu_mref` 0.3, `bu_cmin_rot` 0.05, `bu_sh_off`, `bu_budget` 0.05 m-eq, `bu_bw` 0.03, `bu_btau` 3 s, `bu_kprog` 1 | Boot unfold:<br>- For a rotation-dominant stick the corner must be J2 AND J3 near the stowed limits (AND factor: full within 0.5 rad, zero at 1.0 rad).<br>- The pull rate is scaled by stick fraction / 0.3.<br>- A rotation-only stick needs a positive along-cosine.<br>- The shoulder escape fades out while unfolding.<br>- The unfold's sideways tool motion, net of the progress made with it, is charged to a 5 cm-eq budget. Past the budget the posture pull and the u-relaxation fade out. |
| `sw_pin_band` (on) | `sw_pin_on` 0.05, `sw_pin_w` 0.05 | The small-stick n0 (J4/J6) pin applies only for \|q5\| < 0.10 (full pin at ≤ 0.05), not over the whole g5 band (< 0.27). The big-stick gate uses the base "need" (first-order J4 rate > sw_vcap = 1 rad/s), so plain Jacobian motion that fits the joint speed is kept, as in base. |
| `sw_acc_cap` (on), `sw_mref` 0.5 → **0.4** | `sw_acc_mref` 0.5 | The sustained-demand swing (after `sw_acc` saturates) is capped at v_sw × min(1, stick/0.5). `sw_acc` leaks while released and survives a continuation reset, so taps accumulate. The stick ramp reaches 1 at 40 % stick instead of 50 %, so the swing starts earlier for 20-30 % sticks. |
| `sw_gate_rise` (0.05 s) | | The n0 cost weight can rise 0 → 1 no faster than 0.05 s. A one-tick jump at a stick reversal near q5 = 0 caused a 4-tick J1 zig-zag. |
| `bu_tau_s` option (0 = off) | | Low-pass of the boot stall signal. Tried for the chatter, but it cost boot seeds 515/517 0.07-0.10 and the latch made it unnecessary. |

New methods: `_is_continuation`, `_stop_ss`, `_unw`, `_bu_trans`. `_elbow_cross_gate`, `_band_gated` and
`_unfold_terms` have `[FINAL]` branches. Hooks in `reset`, `_bounds` (accel-free bounds for `stop_ss`), `step`
(stop branch, swing-gate rate limit and sw_acc leak, unfold budget bookkeeping), `_creep_update` and `_shoulder_bias`.

## Per-finding status (repro numbers: merged → final; base where useful)

1. **Small-stick rotation dead near a straight wrist out to |q5| ≈ 0.25: FIXED for |q5| ≥ 0.10. Below that it is gate-bound.**
   - `q5_sweep.py`, lost-axis rotation, progress final / merged / base:
     - q5 0.12, 3 %: 0.695 / 0.056 / 0.695
     - q5 0.16, 10 %: 0.835 / 0.080 / 0.835
     - q5 0.20, 3 %: 0.881 / 0.078 / 0.881
     - q5 0.25, 3 %: 0.936 / 0.504 / 0.936
     - q5 0.16, 30 %: 0.911 / 0.398 / 0.972
   - `fine_everywhere.py` (seed 11, 24 poses), rotations with |q5| < 0.27: mean 0.731 (merged 0.676, base 0.802). Episodes losing > 0.2 vs base: 41 (merged 59).
   - 30 % stick at q5 0.02 / 0.05 / 0.08: 0.363 / 0.472 / 0.596 (merged 0.217 / 0.293 / 0.362; base 0.737 / 0.833 / 0.888). Whip 87 / 74 / 63 (merged 105 / 87 / 75; base 71 / 61 / 56).
   - Not fixable below |q5| ≈ 0.08 under the gates: any first-order counter-rotation there has whip 8/|sin q5| > 100 rad/m. fine.whip_max ≤ 15 is measured at q5 = 0.02 for 1-10 % sticks, so the pin must be full there. The 30 % case is held back by the stick-proportional swing cap that finding 2 asks for.
2. **Delayed J4 swing, then up to 1.25 rad/s: FIXED (rate). The dead time is gate-bound.** `wrist_hold.py`, pose q5 = 0.02, J4 peak:
   - Lost axis 20 %: 0.57 rad/s (merged 1.25). 10 %: 0.27 (0.69). 30 %: 0.77 (1.41).
   - Taps now accumulate: lost 20 % 0.176 (0.084), lost 30 % 0.617 (0.305), rz 30 % 0.632 (0.386).
   - Hold progress at 30 % improves: lost 1.5 s 0.366 (0.223), 4 s 0.755 (0.707).
   - The cost is slower progress at 10-20 % on long holds: lost 10 % for 8 s 0.232 (0.46); lost 20 % for 4 s 0.445 (0.535).
   - Starting the swing from the first tick at ≤ 10 % is not possible under fine.whip_max ≤ 15. That gate measures exactly those 1.5 s, and any J4 travel with no tool motion counts as whip.
3. **Boot unfold fires far from the corner: FIXED.**
   - `boot_leak.py 5 16`, worst unasked translation on rotation commands: 3 % 0.8 mm (merged 19.5), 10 % 5.0 mm (19.3), 30 % 17.4 mm (61). All are identical to boot_unfold = false.
   - Translation commands: worst unasked rotation equals nb ±1 mrad, and progress is equal.
   - `trace.py` pose [1.317,-0.414,2.384,…], 1 % wx: translation 0.37 mm (merged 10.2) with the correct rotation sign.
4. **elbow_cross flips the elbow to the far branch: FIXED.** `farbranch.py` (q3* crossings, far-branch time):
   - Boot 501-520: 2 crossings, 0.0 s far, q3 max 2.975. Merged: 10 crossings, 69.7 s far, q3 up to 3.491. The 2 crossings are seed 504: J2 at −3.11 (pinned), translation stick, J3 at 0.1 rad/s, back within 0.12 s. That is the allowed trap-1175 path.
   - READY 601-620: 0 crossings, q3 max 2.963 (merged 10).
   - Seed 503 session progress 0.691 (merged 0.631).
5. **J3 −86 rad/s² step when the band re-arms: FIXED.** `jerk_find.py ready 612`: max qdd 20.0. READY sessions: qdd_max 20, jerky 0 (merged 23.3 / 0.05).
6. **Creep budget resets on every release (operator j6_repush): FIXED.** `j6_repush.py`: 7.3 / 7.3 / 7.4 mm for hold / 6 × 1 s / 12 × 0.5 s re-presses (merged 7.3 / 79.6 / 101.9; base 122.6-122.9).
7. **Freezes 2-5x base: NOT FIXABLE under the gates (design of graft #2). Final is no worse than merged.**
   - 50 boot sessions (501-550): stuck 0.049, freezes > 1 s 0.78 per session (merged 0.051 / 0.80; base 0.022 / 0.34).
   - 20 READY sessions: 0.040 / 0.60 (merged 0.042 / 0.70; base 0.013 / 0.15).
   - The verifier's loosening breaks the gate. u_pin0/1 = 0.8/1.0 halves stuck (boot 10 seeds 0.072 → 0.037) but gives j6_hold.creep_m 0.084 (FAIL). pin_r 0.5/0.7 gives 0.075 (FAIL), and cb_free 0.02 gives 0.012 (FAIL). The j6 stop and the session freezes have the same unwanted/along signature, so no threshold separates them.
   - `info()['limiting']` already says e.g. "blocked: J5 at -limit". Surfacing it in the node status and StuckDetector log is a node change (not made here).
   - Worst single freeze, READY 617: 2.74 s (merged 1.73). The latch turned the merged 50 Hz stop/go buzz into a clean stop.
8. **boot_random fix does not generalise: ADDRESSED / measured.**
   - 50 boot seeds (node emulation): final 0.8133, merged 0.8100, base 0.8046. Final beats base by > 0.05 on 3 seeds and is worse on 3; vs merged 4 better, 2 worse. Sessions below 0.75: 8 each.
   - Seed 99 (the gate) 0.760: margin 0.010, and chaotic (±0.03 from unrelated settings). Seed 503 0.691 (merged 0.631), seed 513 0.853 (merged 0.670).
   - The gate itself still scores one seed (gates.py is read-only).
9. **Period-2 stop-factor limit cycle: FIXED.**
   - `chatter.py` (visible + holdout): 0 runs (merged 8 runs / 198 ticks).
   - `dig2` J1-pinned push (`tools/altruns.py`): 0 runs (merged J4 ±18 rad/s² for 16 ticks).
10. **elbow_cross re-arm J3 step up to ~70 rad/s²: FIXED.** `elbow_snap.py` worst J3 \|qdd\| after the outward turn: 20.0 ramped and unramped (merged 58.7 / 69.3).
11. **Elbow flip after release + reset: FIXED.**
    - `p4_elbow_flip.py`, x4_z.5_rel_x1_-x2: inward 0.942 (merged 0.062; base 0.942). All 5 sequences: n_cross 0, max q3 ≤ 2.963.
    - `p5_flip_escape.py`: inward 0.942 with and without the reset.
12. **J3 spikes of 78-126 rad/s² at re-arm (traps lens): FIXED.**
    - `p12_elbow_jerk.py 80 51`: qdd > 30 in 0 of 80 episodes, max 20 (merged 2 of 80, 126.4).
    - `combo_trace stretch_wsing_J4|-tool_x`: J3 peak 15 (merged 78).
13. **Pulsed stick into the J6 stop still creeps about 11 cm: FIXED.** `p1_pulsed_creep.py`:
    - 20 × (0.5/0.2 s): 1.15 cm (merged 11.32; base 12.40).
    - 10 × (1.0/0.3 s): 1.09 cm (8.05). 30 × (0.3/0.3 s): 1.87 cm (9.97).
    - The residual over 0.73 cm is about 0.5 mm per re-press, while the stop re-engages at the push start.
14. **Boot unfold + shoulder escape add large unwanted motion in the corner: MOSTLY FIXED.**
    - 1711 (1 s): 0.122 / off 0.59 (merged 0.004 / 0.86; base 0.170 / 0.19). Over 3 s the tool moves 11 cm (merged 29 cm; base 7.4).
    - 2629: off 0.50 (0.85). 1101: off 0.56 (0.79).
    - Trapfind off is better than merged by > 0.2 on 18 cases and worse on 1.
    - `p10` (10 corner poses × 18 commands, 2 s): perpendicular 5.2 cm mean (merged 5.7; final with boot_unfold off 4.0; base 3.6). Progress 0.672 (base 0.634).
    - A tighter budget costs the boot_random gate: bu_budget 0.03 gives seed 99 0.747 (FAIL) for perpendicular 5.0 cm. Seed 99's escape (segs 6-7) needs about 4-5 cm-eq of net sideways unfold.

## Final full gate (`gfull.txt`, solver md5 936559be…; the current file differs only in two comments, and its quick gates are identical, `q_final_check.txt`)

Same 3 FAILs as merged. The others pass.
- fine.whip_max 12.52 (merged 6.98). That is the price of sw_mref 0.4 for 20-30 % sticks.
- holdout.progress 0.7565 (merged 0.7596): chatter_wrist −0.010 from sw_pin_band, stretch_wrist_combo −0.004 from the q3* wall, random_holdout_boot −0.009.
- trap: 13 spec traps, all a subset of merged's 14 (1593 is gone). 0 strict; 1175 is 0.864 (merged 0.988).
- sweep77 0.8195 (merged 0.8166).

Remaining FAILs, unchanged reasons from the merger report:
- boot_yaw.translation 0.0777. q = 0 yaw is the lost wrist axis.
- fine.progress_min 0.215. Rotation about the lost axis at q5 = 0.02 needs more than 100 rad/m.
- holdout.progress 0.7565. slow_fine and big_yaw conflict with the whip and j6 targets.

## Timing
`verify/verify_hardware/timing.py`, run alone over 13 600 ticks:

| | median | p99 | p99.9 | max | > 5 ms |
|---|---|---|---|---|---|
| final | 0.658 ms | 1.084 ms | 1.205 ms | 1.501 ms | 0 |
| base | 0.399 ms | 0.691 ms | | | |

trapfind per-case ms_p99: median 0.84, max 2.20.

## Files
- `solver.py`, `final.diff` (vs merged)
- `gfull.txt` / `gfull.json` / `trap.json` (final full run)
- `q*.txt` quick runs: q4_upin, q10a, q10b are the rejected stop loosenings; q5_noss, q8a/b the stop_ss and sw_mref trials.
- `tools/`:
  - `equiv_final.py`
  - `scen.py`, `seg99.py`, `trace99.py`: scenario, per-segment and seed-99 runs
  - `trapsub.py`, `case_q.py`: trap subsets
  - `chat1.py`, `altruns.py`, `tr_ticks.py`: chatter checks and traces
  - `sess_ab.py`, `sess_fr.py`, `sess_cmp.py`: node sessions
  - `cmp_wh.py`, `leak_sum.py`, `p10one.py`
- `verify/`: repro copies and their outputs:
  - `out_q5.txt`, `out_wrist_hold.txt`, `boot_leak.jsonl`, `fine_final.jsonl`
  - `far_boot.jsonl`, `far_ready.jsonl`, `sess_boot_final.jsonl`, `sess_ready_final.jsonl`
  - `out_chatter.txt`, `out_elbow.txt`, `out_j6.txt`, `out_p1.txt`, `out_dig2.txt`
  - `p4.txt`, `p5.txt`, `p12.txt`, `p10.txt`, `combo.txt`, `out_timing.txt`, `out_trace_f1/f3.txt`
