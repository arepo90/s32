# qp_dik merged hybrid (wrist + elbow + boot + hygiene tracks, plus merge fixes)

`solver.py` = `cands/qp_dik/solver.py` + the four track grafts (`hybrid/<track>/graft.diff`) + two merge-time
additions (creep budget, elbow crossing gate). Every feature has a flag that defaults ON. All four track
flag groups switched off reproduce each track's own solver exactly: `tools/equiv.py` gives max |dq| = 0.0 on five
visible scenarios for each track.

## Features (params and defaults)

| Graft | Flag (default) | Tunables (defaults) | What it does |
|---|---|---|---|
| #3 wrist swing rate proportional to lost demand | `sw_prop` (True) | `sw_wref` 0.5, `sw_vfull` 0.15, `sw_wfull` 0.5, `sw_mref` 0.5, `sw_pow` 3, `sw_mdecay` 2, `sw_lead` 0.05, `sw_gmix` True, `sw_acc_on/full/tau` 0.10/0.20/5 | J4/J6 null rate scales with the lost demand and the stick ramp, with no floor. A small stick no longer whips the wrist. |
| #4 non-local limit-aware J4 branch | `sw_branch` (True) | `sw_hyst_err` 0.10, `sw_hyst_rot` 0.35, `sw_dwell` 0.3, `sw_s_tie` 0.05 | Exact spherical-wrist J4 target mod pi; picks the branch by residual after J4/J6 limits, with hysteresis and dwell. |
| #5 exact arm/wrist coupling | `sw_couple` (True) | `sw_floor_arm` 1e-4 | Wrist demand uses the closed-form beta fixed point and an SVD pseudo-inverse of the arm. |
| #6 elbow branch safety | `elbow_urdf`, `elbow_probe`, `elbow_recentre` (True) | `elbow_tie` 0.02, `v_rc` 0.3, `k_rc` 3, `a_rc` 5, `pr_*` | q3* from the URDF (2.97289); exact-stretch start latch (near branch canonical, two-sided probe veto); bounded re-centre out of the keep-out band. |
| #6 shoulder escape | `sh_escape`, `sh_j1hold` (True) | `mu_sh` 2, `sh_w1` 1, `sh_need0/w` 1/1, `sh_demand` 0.03, `sh_kr` 4, `sh_vr` 1, `sh_j1room` 0.1, `sh_rfrac` 0.5, `sh_lock` 0.01, `sh_rot` 0 | Soft radial wrist-centre bias that gives J1 a lever when the wrist centre is on the J1 axis. |
| #7 boot-corner unfold | `boot_unfold` (True) | `bu_band` 0.5, `bu_s_on/w` 0.5/0.3, `bu_w` 0.1, `bu_v` 0.6, `bu_k` 3, `bu_off2/3` 0.8/0.8, `bu_cmin/cw` -0.2/0.3, `bu_rise/fall` 0.1/0.5, `bu_relax` 3, `bu_ang` 0.5 | J2/J3 posture pull out of the stowed corner while stalled there, and a relaxed unwanted-ratio shrink. |
| #2 stop, don't creep, at a pinned joint | `stop_creep`, `pin_probe` (True) | `u_pin0/1` 0.5/0.65, `pin_r0/1` 0.30/0.45, `pin_tol` 0.02, `rho_stop` 1e-3, `stop_generic` False | Pinned and responsible (free-probe re-solve), so rho goes to ~0 and the QP stops instead of creeping. |
| MERGE: bounded creep | `creep_budget` (True) | `cb_free` 0.010 m-eq, `cb_w` 0.004, `cb_tau` 2 s | The #2 stop engages only after cb_free of weighted sideways tool motion in this push. The budget leaks back while not blocked and resets on release. |
| #8 input hygiene | `hygiene` (True) | `twist_max` 50, `a_oor` 8, `v_oor` 1, `oor_margin` 0.005 | A NaN or absurd twist is treated as a release. A NaN q continues from the last command. An out-of-range q is ramped back in, never snapped. Adds the `info()` status method; per-tick data is in `self.diag`. |
| MERGE: elbow crossing gate (trap fix) | `elbow_cross` (True) | `elb_out` 0.3 | The keep-out band (and re-centre) is a wall only while the wrist-centre demand is radially outward (cos > elb_out) or the stick is released. Tangential or inward demand may cross q3*. Re-armed inside the band, J3 brakes at a_lim instead of stepping. Branch side follows q3 outside the band. |

## How the interactions were resolved

- `self.info` is shadowed by the hygiene `info()` method, so the per-tick dict is `self.diag` everywhere. The boot `boot` key and the elbow `sh` key were added to `diag`.
- Boot vs hygiene: the hygiene free-probe u is divided by the same boot relaxation (1 + bu_relax*level) as u, so `resp = u - u_free` is consistent in the corner. Boot hook 3/3 (bu_sprev) sits after the final solve, as the boot track requires.
- Elbow vs hygiene: `_recentre` runs before the acceleration box, and the hygiene `_oor_guard` early return is still the last step of `_bounds`. The elbow crossing gate also gates `_recentre` (`and self._elbow_on`).
- Wrist vs boot: the boot stall signal did not fire in boot_yaw after the merge. boot_yaw translation 0.0777 equals the wrist track alone, so `bu_ang` was left at 0.5.
- Hygiene vs everything: merged spec traps were 55 before the creep budget (hygiene alone had 69). The extra soft terms (shoulder, unfold) give some pinned cases a non-pinned way forward.
- The order of soft terms in step() is: swing n0 cost, elbow latch, shoulder bias, (elbow cross gate), bounds, boot unfold, solve, adapt, stop factor (with creep budget), re-solve.

## Gate card (final full run, `gfull.txt` / `gfull.json`)

| gate | base qp_dik | merged | |
|---|---|---|---|
| visible.progress (>=0.88) | 0.8955 | 0.8918 | PASS |
| holdout.progress (>=0.78) | 0.7837 | **0.7596** | **FAIL** (see limitations) |
| boot_random.progress (>=0.75) | 0.536 | 0.769 | PASS (fixed) |
| boot_yaw.progress (>=0.60) | 0.608 | 0.610 | PASS |
| boot_yaw.translation_m (<=0.02) | 0.0775 | 0.0777 | FAIL (unchanged) |
| fine.whip_max (<=15) | 143.8 | 6.98 | PASS (fixed) |
| fine.progress_min (>=0.70) | 0.241 | 0.218 | FAIL |
| j6_hold.creep_m (<=0.01) | 0.1226 | 0.0073 | PASS (fixed) |
| oor_q0.ok | 0 | 1 | PASS (fixed) |
| nan_twist.ok | 1 | 1 | PASS |
| shoulder_wrist.progress (>=0.5) | 0.238 | 0.821 | PASS (fixed) |
| chatter.progress (>=0.70) | 0.793 | 0.792 | PASS |
| push_inward.min (>=0.80) | 0.922 | 0.922 | PASS |
| zero_stop.stop_qdd (<=25) / residual | 20.0 / 0 | 20.0 / 0 | PASS |
| sweep77.progress_mean (>=0.80) | 0.8243 | 0.8166 | PASS |
| trap.spec_traps (<=60) | 8 | 14 | PASS |
| trap.strict_traps (==0) | 1 | 0 | PASS (fixed: id 1175) |
| violations (visible, holdout, sweep, trap) | 0 | 0 | PASS |

step(): median 0.58 ms, p99 0.93 ms, max 1.25 ms over 10669 ticks of random_joystick, random_joystick_fast and boot_zero. Base: 0.37 / 0.63 / 0.91 ms. trapfind per-case p99: median 0.83 ms, max 2.53 ms.
Boot dev seeds (`hybrid/boot/bootdev.py`): seed 99 0.769, dev mean 0.752 (boot_unfold off: 0.532 / 0.697).

### Alternative "holdout" profile (measured, quick gates, `g3_holdprof.txt`)
`{"sw_prop": false, "sw_branch": false}` gives holdout 0.7995 PASS (slow_fine 0.934). fine.whip_max goes back to 138 (FAIL) and chatter to 0.782. Everything else is as in the default card.

## Known limitations (with numbers)

1. **holdout.progress 0.7596 < 0.78.** This is a direct conflict between targets:
   - slow_fine 0.934 -> 0.648. Its first 1.5 s is tick for tick the fine ty-10% probe. The base reaches 0.934 only by swinging J4 1.4 rad there, which is the 144 rad/m whip that fine.whip_max <= 15 forbids. The wrist track's non-causal oracle (swing forced on from tick 150) reaches only 0.797.
   - big_yaw 0.888 -> 0.761. It is j6_hold mirrored: same READY pose, with J6- pinned instead of J6+. Every unit of yaw progress after the pin comes with about 20 mm/s of translation. With the creep budget: cb_free 0.010 gives j6 0.0073 and big_yaw 0.761; cb_free 0.014 gives 0.0092 and 0.768; cb_free 0.020 gives 0.0124 and 0.781.
   - Even with j6 given up (big_yaw 0.888) and the oracle slow_fine, the mean only reaches about 0.80. With whip and j6 both fixed, the best is about 0.76.
   - The alternative profile above passes holdout but gives back the whip fix.
2. **fine.progress_min 0.218 < 0.70.** At the fine pose (q5 = 0.02), weighted sigma_min is 0.0023. Just dropping the lost component caps rz at 0.46 and rx at 0.67, with off-motion about equal to progress. Getting to 0.70 needs a J4/J6 reconfiguration of about 1.4 rad in the 1.5 s window, which is a whip of over 100 rad/m. This cannot be met together with fine.whip_max <= 15.
3. **boot_yaw.translation_m 0.0777 > 0.02.** At q = 0, yaw is exactly the lost wrist axis. J1 and J5 can only yaw about axes 2.8 cm and 18.9 cm from the tool point. Pure yaw from J1+J5 needs J1 at about 6.8x the yaw rate, which gives progress of about 0.44 at the 1.5 rad/s cap, below the 0.60 boot_yaw.progress gate. The alternative is to move the wrist centre radially by about 9 cm out of the folded J2/J3 corner (folded-elbow singular, with both joints on their limits) within 2 s. Neither the boot track nor the merge achieves this. The value is unchanged from base.
4. Non-gated drifts versus base, all from the stop rule (the base reached progress there by creeping): visible.random_joystick 0.819 -> 0.763, joint_limit_roll 0.851 -> 0.796, stuck fractions up (visible 0.008 -> 0.034, sweep 0.017 -> 0.041), sweep77 0.824 -> 0.817. holdout.stretch_wrist_combo 0.864 -> 0.856 comes from elbow_cross.

## Trap clusters (qp_dik stuck-pose hunt -> merged)

Base qp_dik had 8 spec traps (`trap/res_qp_dik.log`), in these clusters:

| cluster | ids | merged |
|---|---|---|
| Stretched-elbow band blocks a tangential motion (J1/J2 at limit, q3 inside the band) | 1175* (strict) | **fixed** 0.131 -> 0.988 (`elbow_cross`) |
| Wrist reconfiguration at a J4 limit | 1520 (+pitch, J4lo) | fixed, 0.731 (cause not isolated) |
| Straight wrist, lost direction | 1743 (-tool_y) | fixed, 0.683 |
| | 1592 (+pitch, RECONFIG_FAR dq 2.33) | remains, 0.142 |
| Folded elbow | 1909 (-x) | fixed, 0.352 |
| Shoulder singularity, vertical command | 1858 (+z, BLOCKED_WORKSPACE strict) | remains, 0.139 |
| J5 limit | 1239 (-tool_y, J5lo) | remains, 0.122 |
| Generic -pitch | 477 | remains, 0.138 |

The merged run (`trap.json`, `trap.log`) has 14 spec traps and 0 strict traps. All 14 have label_strict BLOCKED_LIMIT, RECONFIG_FAR or BLOCKED_WORKSPACE: the 0.3 s target is not reachable within limits, or needs more than 0.6 rad of joint travel. They are stops that the stop-don't-creep rule allows, not freezes.
- New compared with base: 613, 743, 1063, 1103, 1116, 1593, 1715, 1859, 2053, 2845.
- 1116 comes from the shoulder escape. 1103 and 1593 come from the boot unfold. The rest come from the #2 stop after the creep budget is spent.
- Without the creep budget the merge had 55 spec traps. With the hygiene track alone there were 69.

## Changelog

- m0: mechanical merge of four diffs (patch with fuzz), then a hand-repair of the `__init__` signature and body and of the boot hook 3/3 placement. Per-track equivalence was verified (`tools/equiv.py`).
- m1 (`solver_m1.py`, `gfull_m1.*`): holdout 0.7558, spec traps 55, strict 1 (id 1175). GATES FAIL: boot_yaw.translation, fine.progress_min, holdout, trap.strict.
- Added the hygiene free-probe relaxation consistency (boot corner).
- Added `creep_budget` (cb_free 0.010): j6 0.0009 -> 0.0073, big_yaw 0.737 -> 0.761, visible 0.8886 -> 0.8918. On the 55 m1 trap ids, the count below 0.15 went from 55 to 18.
- Added `elbow_cross` (from `trap/qp_dik/solver_fix.py` elbow_gate, with braking re-arm): strict trap 1175 fixed. Spec traps 55 -> 14. stretch_wrist_combo -0.008.
- m2 = final (`solver.py` == `solver_m2.py`): full card above.

## Files

- `solver.py`: merged solver. `solver_m1.py` / `solver_m2.py` are snapshots.
- `gfull.txt` / `gfull.json`: final full gates. `g1`-`g3`: quick runs. `g3_holdprof.*`: alternative-profile quick run.
- `trap.json` / `trap.log`: trapfind on the final solver.
- `tools/`:
  - `equiv.py`: per-track equivalence.
  - `seg.py`: per-segment scenario breakdown.
  - `probe.py`: j6, big_yaw, slow_fine and trap-id subset.
  - `case.py`: single trap-case trace.
  - `m1traps.json` / `hyg69.json`: trap id lists.
