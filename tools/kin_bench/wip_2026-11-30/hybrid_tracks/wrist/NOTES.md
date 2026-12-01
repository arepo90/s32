# Wrist track: grafts #3, #4, #5 on qp_dik

Files in this dir:
- `solver.py`: qp_dik plus the three grafts. All of them sit behind flags that default ON.
- `graft.diff`: `diff -u cands/qp_dik/solver.py hybrid/wrist/solver.py`.
- `g0.txt`, `g1.json`: quick gates for the base and for this track. `gfull.txt` / `gfull.json`: the final `--full` run.
- `probe.py`: per-case wrist probes (fine sticks, boot yaw, chatter, lost_dir, slow_fine).
- `trace_sc.py`, `trace_boot.py`: per-tick traces with the solver internals.
- `decomp.py`, `geom.py`: geometry and lost-direction analysis.

## What changed (hook points for the merger)

Everything new lives in four methods: `_wrist_demand`, `_branch_plan`, `_branch_base`, `_wrist_swing`. The base code is touched in four places only, each marked `[WRIST TRACK]`:

1. **`__init__` signature**: new kwargs after `neo_xi`: `sw_prop, sw_branch, sw_couple, sw_wref, sw_vfull, sw_wfull, sw_mref, sw_pow, sw_mdecay, sw_hyst_err, sw_hyst_rot, sw_dwell, sw_s_tie, sw_floor_arm, sw_acc_on, sw_acc_full, sw_acc_tau`.
2. **`__init__` body**: one block that stores them, placed just before `self.n0 = ...`.
3. **`reset()`**: three new state fields after `self.sw_dir = 0.0`: `sw_d`, `sw_held`, `sw_acc`, `sw_m`.
4. **`step()`**: the single call `self._swing_pref(...)` becomes a dispatch.
   - If any of the three flags is on, it calls `self._wrist_swing(q, z, pj, pe, J, v + fb, v)`.
   - If all three flags are off, it runs the original `_swing_pref` unchanged, so the base behaviour is bit-for-bit.
   - The return contract `(r_sw, gate, need)` and the way the QP consumes it are unchanged: `H += mu_sw*gate*n0 n0'`, `g -= mu_sw*gate*n0*sqrt(2)*r_sw`.

Nothing else in `step()`, the QP, the bounds, the release path or the adaptation is touched. The other tracks (elbow, boot, hygiene) should merge cleanly unless they also edit the `_swing_pref` call site or the `n0` cost lines.

## The three grafts

**#5 Exact arm/wrist coupling (`_wrist_demand`, flag `sw_couple`).**
- The arm is solved for the wrist-centre velocity implied by the angular velocity the wrist can actually achieve, w - beta n (n = a4 x a5). It is not solved for the full w.
- The fixed point is a scalar and has a closed form:
  - qa = Ja^+ (v - w x r) + beta Ja^+ (n x r)
  - beta = beta0 / (1 + n . Jwa Ja^+ (n x r))
  - with a guard when that denominator is below 0.2.
- Ja^+ is an SVD pseudo-inverse that drops modes below `sw_floor_arm`. The base used a 1e-4 Tikhonov damping instead.
- This changes only the swing demand (alpha, beta). The QP is unchanged.

**#4 Non-local, limit-aware J4 branch (`_branch_plan`, flag `sw_branch`).**
- The alignment angle is dp = atan2(beta, alpha) mod pi. This is the exact spherical-wrist subproblem: a5 rotates about a4 under J4, and J6 = -dJ4/cos q5 keeps the tool orientation.
- Two candidates are evaluated: d = +1 (delta = dp) and d = -1 (delta = dp - pi). For each, t is the fraction of the rotation that fits both the J4 and J6 limits (with `sw_margin`), and the residual is |delta|(1 - t).
- The order is:
  1. smallest residual;
  2. then, only when |sin q5| >= `sw_s_tie` = 0.05, the branch whose first-order J4/J6 effect helps the demand (this is decoupled_wrist's s_tie idea);
  3. then the smaller rotation;
  4. then +1.
- Hysteresis and dwell: the current branch is left only after `sw_dwell` = 0.3 s, and only if the other branch cuts the residual by more than 0.10 rad, or has an equal residual and is more than 0.35 rad shorter.
- The plan enters the QP only through the existing soft cost on n0.
- Steering is never disabled by pinned joints. There is no such logic in qp_dik, and none was added.
- With `sw_branch=False`, the original local scoring (`_branch_base`, verbatim from `_swing_pref`) is used.

**#3 Swing rate proportional to the lost demand (`_wrist_swing`, flag `sw_prop`).**
- The rate is:
  r = d * min(v_sw, k_sw*|delta|*t) * clip(|beta| / (|sin q5| * sw_wref), 0, 1) * ramp
  - ramp = max( min(1, m/sw_mref)^sw_pow , smoothstep((acc - sw_acc_on)/(sw_acc_full - sw_acc_on)) )
  - m = peak-held stick magnitude: max(|v|/0.15, |w|/0.5), decaying at 2 /s, so a stick reversal does not stall the swing.
  - acc = leaky integral (tau 5 s) of the lost rotation the operator has asked for. With the defaults it only matters for long holds (about 4 s or more at a 10% stick); see the honest notes below.
- There is no hard floor: the rate goes to zero with the lost demand and with the stick.
- The cost weight is `mu_sw * g5`, gated only by q5 proximity. It is no longer gated by `need >= 1` and stick magnitude. So inside the near-singular band the J4/J6 null rate is set by r. Without this, the QP's own weak first-order counter-rotation (about 8/|sin q5| rad per m-eq) is itself a whip: the base whips 31 rad/m at a 1% stick with the swing off.
- With `sw_prop=False`, the base gate and the constant-rate law are used.

## Results (quick gates, defaults; base in brackets)

| gate | this track | base | threshold |
|---|---|---|---|
| fine.whip_max | **6.31 PASS** | 143.8 | <= 15 |
| fine.progress_min | 0.219 FAIL | 0.241 | >= 0.70 (infeasible, see below) |
| boot_yaw.translation_m | 0.078 FAIL | 0.077 | <= 0.02 (infeasible locally, see below) |
| boot_yaw.progress | 0.611 PASS | 0.608 | >= 0.60 |
| chatter.progress | 0.786 PASS | 0.793 | >= 0.70 |
| visible wrist_lost_dir / _exact | 0.839 / 0.821 | 0.843 / 0.822 | keep >= base (-0.004 / -0.001; the gates' regression tolerance is 0.02) |
| visible.progress | 0.894 PASS | 0.896 | >= 0.88 |
| **holdout.progress** | **0.741 FAIL** | 0.784 | >= 0.78 (slow_fine 0.934 -> 0.648; see below) |
| push_inward.min, zero_stop, nan_twist, violations | unchanged / PASS | | |

The full-run numbers (sweep77, trapfind) are in `gfull.txt`.

## Honest notes: targets that cannot be met, with numbers

**1. fine.progress_min >= 0.70 together with fine.whip_max <= 15 is infeasible at q5 = 0.02.**
- At q0 = [0, -1.7, 0.969, 0, 0.02, 0], the weighted Jacobian has sigma_min = 0.0023. The lost unit twist is u = (0, .36, 0, .58, 0, -.73) (weighted, base frame), and the commands' components along it are:
  - rz: 0.733
  - rx: 0.576
  - ty: 0.36
- Producing the lost part directly costs 1/sigma, which is about 600 rad of joint travel per m-eq.
- Producing it by reconfiguring needs a J4/J6 swing of about 90 deg (3 rad of travel). At a 10% stick that is 3 rad against about 0.02 m-eq of tool motion in 1.5 s, which is a whip of about 150.
- So with whip <= 15, the best achievable is to drop the lost component: progress = 1 - c_lost^2 = 0.46 for rz and 0.67 for rx.
- Measured with the base, swing off, no slowing (rho 1000, adapt off, lam_max 0.05): rz 0.463, rx 0.668, whip <= 4.7.
- qp_dik's "slow, don't bend" slack then halves that (s_ang about 0.47): rz 0.22.
- Raising it to 0.46 means bending instead of slowing. That is the rho/adapt policy (graft #2 / hygiene), not the wrist.

**2. boot_yaw: translation <= 2 cm together with progress >= 0.60 is not reachable by a local servo.**
- The translation is not caused by the J4/J6 swing. With the swing off, the base still translates 8.2 cm at 0.526 progress.
- It comes from the QP yawing with J1: at q = 0 the tool is 16 cm from the J1 axis.
- A zero-translation yaw needs the wrist centre to orbit the tool point at 0.189 m, but at q = 0 the wrist centre is only 2.8 cm from the J1 axis. Even after alignment, the zero-translation yaw rate is capped at about 0.22 rad/s, because J1 would need 6.75x the yaw rate.
- Measured frontier on the base, as (progress, translation):

  | setting | progress | translation |
  |---|---|---|
  | rho 10 | 0.608 | 7.7 cm |
  | rho 1 | 0.371 | 4.1 cm |
  | rho 0.1 | 0.184 | 1.45 cm |
  | w_lin 3 | 0.188 | 1.44 cm |

- Reaching both targets would need a planned J1 move of about 90 deg plus a J2/J3 unfold out of the boot corner, which belongs to the boot graft #7.
- The exact coupling (#5) changes the swing demand but cannot change this trade-off. The report's premise that the swing translates the tool does not hold for qp_dik.

**3. fine.whip_max <= 15 conflicts with holdout.progress >= 0.78 (through slow_fine).**
- holdout slow_fine is the same four 10% sticks chained at the same pose.
- The base reaches 0.934 there only because it swings J4 by -1.4 rad during the first 1.5 s (ty). That is exactly the 144 rad/m whip the fine gate forbids.
- Every whip-safe setting measured gives slow_fine of about 0.64-0.65:

  | setting | fine.whip_max | slow_fine |
  |---|---|---|
  | pow 3 (default) | 6.3 | 0.648 |
  | pow 2, mref 0.7 | 15.4 | 0.644 |

- A slow swing (rate proportional to the stick) does not help: it never aligns within 6 s.
- Only stick-independent fast swings recover slow_fine (pow 0 with the base branch: 0.95), and those whip.
- Holdout drops by 0.286/7 = 0.041, to 0.741.
- I did not tune the sustained-demand trigger (acc) to fire just after the gate's 1.5 s window. That would pass both gates by exploiting the probe length.
- If the team prefers holdout, set `sw_pow=0` and `sw_branch=False` (fine.whip goes back to the hundreds), or turn all three flags off (exact base).
- Other tracks may claw some of this back: boot_random 0.536 -> 0.75 adds +0.03 to the holdout mean.

**4. Small regressions.**
- `wrist_lost_dir` 0.843 -> 0.839 and `_exact` 0.822 -> 0.821: the swing ramps in with the stick during the 0.1 s stick ramp-up. This is within the gates' 0.02 regression tolerance.
- `chatter_wrist` 0.793 -> 0.786: about 0.006 comes from the exact coupling (0.792 with `sw_couple=False`).
- `fine.progress_min` 0.241 -> 0.219: the always-on n0 cost removes the base's tiny, whippy direct counter-rotation.
- `stretch_wrist_combo` 0.842 -> 0.832.

**5. `sw_pow=0` is not "base-like".**
- With the always-on n0 cost, a full-rate swing at a 1% stick produces |sin q5|*1.45 rad/s about n, which is larger than the command. Measured: fine whip 620, progress -0.5.
- To get base behaviour, use the flags, not `sw_pow`.

## Interactions with other tracks

- **Boot (#7)**: q = 0 is exactly wrist-singular, so my swing cost is active at boot (weight mu_sw*g5 = 0.02 on n0). A posture/unfold term that also moves J4/J6 would compete with it. Boot yaw's translation is a boot/arm problem, see note 2.
- **Hygiene / creep (#2)**: u_pow or rho changes alter how much of a lost wrist component is slowed versus dropped. That directly moves fine.progress_min (0.22 -> up to 0.46 if bending is allowed) and slow_fine.
- **Elbow (#6)**: no shared code. The two-sided probe from null_escape, if applied to "all near-singular modes", would include the wrist mode. It must not fight the n0 cost: either exclude the wrist mode when g5 > 0, or let it set r_sw.
- **Shared state**: `self.sw_dir` is still used by `_branch_base` and `_swing_pref`. My new state fields are `sw_d`, `sw_held`, `sw_acc` and `sw_m`.
