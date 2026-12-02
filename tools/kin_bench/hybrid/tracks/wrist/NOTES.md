# Wrist track: grafts #3, #4 and #5 on qp_dik

## Summary
- `fine.whip_max` drops from 143.8 to 6.98 (PASS).
- Every gate the base passed still passes, **except `holdout.progress`**: it falls from 0.784 to 0.742 (FAIL).
  - The cause is a single scenario, `slow_fine`: it falls from 0.934 to 0.648.
  - `slow_fine` is four 10 % sticks chained at the fine-probe pose. Its first 1.5 s is identical, tick for tick, to the `fine` ty-10 % probe.
  - The base scores 0.934 only because it makes the 144 rad/m whip that `fine.whip_max` forbids.
  - Even an oracle that swings only after the fine-probe window reaches 0.797. That is not enough: it gives a holdout mean of about 0.764.
  - These two gates are mutually exclusive for any causal controller. The numbers are below.
- `fine.progress_min >= 0.70` and `boot_yaw.translation_m <= 0.02` are not reachable by the wrist. The numbers are below.

Status of the previous attempt:
- The interrupted attempt is kept as `solver_v1.py`.
- Its quick gates are in `g1.txt`. Its full run is in `gfull_v1.txt` / `gfull_v1.json`.
- This version continues from it.

## Files
| file | what |
|---|---|
| `solver.py` | qp_dik plus grafts #3/#4/#5. Every flag defaults ON. |
| `graft.diff` | `diff -u cands/qp_dik/solver.py hybrid/wrist/solver.py` |
| `gfull.txt` / `gfull.json` | final `--full` gate run (5 min 14 s) |
| `g6.txt` / `g6.json` | final quick gates |
| `g0.txt` | quick gates for the base |
| `solver_v1.py`, `g1.txt`, `gfull_v1.*` | previous (interrupted) attempt, for comparison |
| `fs.py` | wrist trade-off probe: fine whip/prog per case, slow_fine per segment, chatter, lost_dir, boot_yaw |
| `oracle.py` | MEASUREMENT ONLY. Forces the swing on from tick T, to bound slow_fine. |
| `tr.py` | per-tick trace with solver internals (any scenario, `fine:<s>:<ax>`, `boot_yaw`) |
| `segcmp.py` | per-segment progress of a scenario across configurations |
| `decomp.py`, `geom.py` | lost-direction and boot geometry |
| `timing.py` | step() timing |

## Hook points for the merger
All new logic lives in four new methods, inserted right after `_swing_pref`:
- `_wrist_demand`
- `_branch_plan`
- `_branch_base`
- `_wrist_swing`

The base code is touched in four places, each marked `[WRIST TRACK]`:

1. **`__init__` signature.** New kwargs are appended after `neo_xi`:
   - `sw_prop, sw_branch, sw_couple`
   - `sw_wref, sw_vfull, sw_wfull, sw_mref, sw_pow, sw_mdecay, sw_lead, sw_gmix`
   - `sw_hyst_err, sw_hyst_rot, sw_dwell, sw_s_tie, sw_floor_arm`
   - `sw_acc_on, sw_acc_full, sw_acc_tau`
2. **`__init__` body.** One block stores these. It sits just before `self.n0 = ...`.
3. **`reset()`.** New state goes after `self.sw_dir = 0.0`: `sw_d`, `sw_held`, `sw_acc`, `sw_m`, `sw_mraw`.
   - `_wrist_swing` also writes a scratch attribute, `self._stick_m`, before reading it.
4. **`step()`.** The single line `r_sw, gate, need = self._swing_pref(...)` becomes a dispatch:
   - If any of `sw_prop`, `sw_branch` or `sw_couple` is on, it calls `self._wrist_swing(q, z, pj, pe, J, v + fb, v)`.
   - Otherwise it calls the original `_swing_pref`.
   - With all three flags off, the base is reproduced bit for bit: the max |dq| difference over 6018 ticks of random_joystick is 0.0.

The return contract `(r_sw, gate, need)` is unchanged, and so is the way the QP consumes it:
- `H += mu_sw*gate*n0 n0'`
- `g -= mu_sw*gate*n0*sqrt(2)*r_sw`

Nothing else is touched: not the QP, the bounds, the slack/adapt logic, the release path, the reference or `info`.

## What the grafts do

**#5 Exact arm/wrist coupling (`_wrist_demand`, flag `sw_couple`).**
- The arm is solved for the wrist-centre velocity implied by the angular velocity the wrist can actually achieve, w - beta n, with n = a4 x a5. It is not solved for the full w.
- The fixed point is a scalar and has a closed form:
  - qa = Ja^+ (v - w x r) + beta Ja^+ (n x r)
  - beta = beta0 / (1 + n . Jwa Ja^+ (n x r))
  - There is a guard when |denominator| < 0.2.
- Ja^+ is an SVD pseudo-inverse that drops modes below `sw_floor_arm`. The base used a 1e-4 Tikhonov damping instead.
- Effect: the lost demand comes out about 0.7x the base's damped estimate near J5 = 0. `sw_wref = 0.5` (see #3) puts the gate's onset back where the base's tuning had it.
  - With `sw_wref = 1.0`, chatter is 0.782. With 0.5 it is 0.792; the base is 0.793.

**#4 Non-local, limit-aware J4 branch (`_branch_plan`, flag `sw_branch`).**
- dp = atan2(beta, alpha) mod pi. This is the exact spherical-wrist subproblem: a5 turns about a4 under J4, and J6 = -dJ4/cos q5 holds the tool.
- Two candidates are evaluated: d = +1 (delta = dp) and d = -1 (delta = dp - pi). For each:
  - t is the fraction of the rotation that fits both the J4 and the J6 limits, minus `sw_margin`;
  - the residual is |delta|(1 - t).
- The choice order is:
  1. smallest residual;
  2. then, only when |sin q5| >= `sw_s_tie` = 0.05, the branch whose first-order J4/J6 effect helps the demand (the donor's s_tie);
  3. then the smaller rotation;
  4. then +1.
- Hysteresis and dwell: the current branch is left only after `sw_dwell` = 0.3 s, and only if the other branch either
  - cuts the residual by more than `sw_hyst_err` = 0.10 rad, or
  - has an equal residual and is more than `sw_hyst_rot` = 0.35 rad shorter.
- The plan enters the QP only through the existing n0 soft cost. Steering is never disabled by pinned joints.
- With `sw_branch=False`, the base's local scoring (`_branch_base`, verbatim) is used.

**#3 Swing rate proportional to the lost demand (`_wrist_swing`, flag `sw_prop`).**
- The rate is r = d * min(v_sw, k_sw |delta| t) * clip(|w_n| / (|sin q5| w_ref), 0, 1) * ramp. There is no floor.
- The ramp is ramp = max( min(1, m/sw_mref)^3 , smoothstep((acc - 0.10)/0.10) ).
- m is the stick magnitude, max(|v|/0.15, |w|/0.5), computed as follows:
  - It is peak-held, decaying at 2 /s, so a stick reversal does not stall a swing.
  - It gets a rate lead, m + 0.05 s * max(dm/dt, 0), and the lead is not peak-held. A stick that is ramping up counts as where it is heading. This recovers the base's `wrist_lost_dir` (0.839 -> 0.843) and costs +0.7 rad/m of fine whip.
- acc is the leaky integral (tau 5 s) of the lost rotation the operator has asked for. It only matters for a small stick held into the lost axis for about 4 s or more, where it eventually reconfigures instead of refusing forever.
- n0 pin weight (`sw_gmix`, new, default ON): gate = g5 * max(1 - ramp, base_gate).
  - Small stick: the J4/J6 null rate is pinned to r. This kills the QP's own first-order counter-rotation whip, which is 31 rad/m at a 1 % stick with the swing off.
  - Big stick: the base gate applies, so the QP may still counter-rotate J4/J6 as a first-order substitute where the decoupled demand sees nothing, for example with J1 pinned.
  - Without `sw_gmix`, the previous attempt lost 0.012 on `random_joystick_fast`. That was seg 24 at J1 = -1.571, which went 0.56 -> 0.27.
  - `sw_gmix` also fixes a forced-swing case: slow_fine seg 4 goes from 0.26 to 0.78 in `oracle.py`.
- With `sw_prop=False`, the base's need/demand gate and its constant-rate law are used.

Tried and dropped (no gain or worse):
- An exact-direction tie tolerance (donor rule, 0.05). It made `boot_yaw.progress` fail and chatter drop to 0.782.
- A fade-out of swings against the exact direction at tilted J5.
- `sw_pow=2, sw_mref=0.7`: fine whip 15.4, slow_fine 0.644.
- An earlier sustained trigger (acc 0.06/0.08): slow_fine 0.614, and it whips 164 rad/m in segments 3 and 4.

## Results

Defaults; base in brackets. The full run took 5 min 14 s, and step p99 is 1.01 ms (base 0.99).

| gate | wrist track | base | threshold |
|---|---|---|---|
| fine.whip_max | **6.98 PASS** | 143.8 | <= 15 |
| fine.progress_min | 0.218 FAIL | 0.241 | >= 0.70 (infeasible, see A) |
| boot_yaw.translation_m | 0.0777 FAIL | 0.0775 | <= 0.02 (not the wrist, see B) |
| boot_yaw.progress | 0.610 PASS | 0.608 | >= 0.60 |
| chatter.progress | 0.792 PASS | 0.793 | >= 0.70 |
| visible wrist_lost_dir / _exact | **0.843 / 0.822** | 0.843 / 0.822 | keep >= base (met) |
| visible.progress | 0.8949 PASS | 0.8955 | >= 0.88 |
| **holdout.progress** | **0.742 FAIL** | 0.784 | >= 0.78 (conflicts with fine.whip, see C) |
| holdout.slow_fine | 0.648 | 0.934 | |
| holdout.stretch_wrist_combo | 0.839 | 0.842 | |
| sweep77.progress_mean | 0.8213 PASS | 0.8243 | >= 0.80 |
| trap spec / strict | 8 / 1 | 8 / 1 | <= 60 / == 0 |
| push_inward.min, zero_stop, nan_twist, all violations | unchanged, PASS | | |
| shoulder_wrist.progress | 0.268 FAIL | 0.238 | >= 0.5 (not this track) |

Notes on the table:
- The trap row lists the same 8 trap cases as the base, including the strict one: id 1175, a J1/J2-limit -z case that is not a wrist case.
- `shoulder_wrist.whip` is 42.6 against 39.8 for the base. It is flagged "REGRESS", but it is not a gated metric.
- boot_random, j6_hold, oor_q0 and shoulder_wrist are unchanged. They belong to other tracks.

## Honest notes: what cannot be met, with numbers

**A. `fine.progress_min >= 0.70` together with `fine.whip_max <= 15` is infeasible.**
- At q0 = [0, -1.7, 0.969, 0, 0.02, 0], weighted sigma_min is 0.0023. The lost unit twist is u = (0, .36, 0, .58, 0, -.73).
- Dropping the lost component gives these best possible progress values (`decomp.py`):

  | probe | best progress |
  |---|---|
  | rz | 0.462 |
  | rx | 0.668 |
  | ty | 0.870 |
  | -tz | 1.0 |

- Getting rz to 0.70 means producing 44 % of its lost component.
  - Producing it directly costs about 0.44 * 0.73 / 0.0023, roughly 140 rad of joint travel per m-eq commanded, a whip of over 100.
  - Producing it by reconfiguring needs a J4/J6 swing of about 80 deg, roughly 2.4 rad of travel, against about 0.02 m-eq of tool motion at 10 %, a whip of about 120. The base measures 126.
  - The only other route is to tilt J5 first as a deliberate off-axis motion, which is a "bend" (off about 2x the command).
- qp_dik's slow-don't-bend adaptation then halves the dropped-component value (s_ang about 0.48): rz 0.22.
- Raising rz to about 0.46 would mean bending instead of slowing. That is the rho/adapt policy (hygiene/#2), not the wrist.

**B. `boot_yaw.translation_m <= 0.02` together with progress >= 0.60 is a boot-corner problem.**
- At q = 0, world yaw is exactly the lost wrist axis.
- After the J4 swing, only J1 and J5 can yaw. The wrist centre is 2.8 cm from the J1 axis, and the tool point is 16.1 cm from it on the other side.
- For a final yaw Theta about the tool point, the end translation is at least |(I - R(Theta)) p_e| - 2|wc| = 0.095 - 0.056 = 3.9 cm at Theta = 0.6 rad.
- Theta is <= 0.35 rad for zero end translation. The instantaneous zero-translation yaw needs J1 at 6.75x the yaw rate.
- Meeting both needs J2/J3 to unfold the wrist centre to about 10 cm from the J1 axis inside 2 s. That is graft #7 (boot).
- With the swing off, the base still translates 8.2 cm, so the J4/J6 swing is not the cause. The exact coupling (#5) does not change this: 7.77 against 7.75 cm.

**C. `fine.whip_max <= 15` and `holdout.progress >= 0.78` exclude each other.**
- `slow_fine`'s first 1.5 s is the fine ty-10 % probe, so any causal controller does the same thing in it.
- With whip <= 15 that segment cannot swing: at best 0.86.
- `oracle.py` turns the swing on only after the fine window, at tick 150. This is not a legal controller. It gets slow_fine 0.797 (segments 0.86 / 0.53 / 0.99 / 0.81), which puts the holdout mean at about 0.764.
- The legal trigger in this solver (sustained lost demand, 0.10 rad) does not fire within slow_fine's 6 s: 0.648.
- Pulling the trigger earlier is worse: 0.06 rad gives 0.614 and whips in segments 3 and 4.
- Options for the team:
  - Accept it. Graft #7 (boot_random 0.54 -> 0.75 would add about +0.03 to the holdout mean) brings a merged holdout to about 0.77.
  - Or prefer holdout and run all three flags off, which gives the base exactly (fine whip 144).

## Interactions with the other tracks
- **Boot (#7):** q = 0 is exactly wrist-singular, so the n0 cost is active at boot. While the stick is small its weight is mu_sw * g5 * (1 - ramp), at most 0.02. A posture/unfold term that also moves J4/J6 will compete with it. Boot yaw translation is a boot/arm problem (note B).
- **Hygiene / creep (#2):** changes to u_pow, rho or adapt alter how much of a dropped lost component is slowed instead of bent. That moves fine.progress_min (0.22 -> up to about 0.46) and slow_fine directly.
- **Elbow (#6):** no shared code. If null_escape's two-sided probe is extended to "all near-singular modes", it includes the wrist mode.
  - It must not fight the n0 cost: either skip the wrist mode while `gate > 0`, or route it through r_sw.
- **Merge conflicts:** only at the `_swing_pref` call site in `step()` and at the reset()/`__init__` tails. `self.sw_dir` is still used by `_branch_base` and `_swing_pref`.
