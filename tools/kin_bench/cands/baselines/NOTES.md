# Baselines: SDLS port, tuned DLS, MoveIt-Servo-like

These are faithful, fairly tuned versions of what the user already tried. Every new
candidate gets measured against them. The main contribution is the per-scenario
**mechanism** of each failure (section 5). All numbers come from
`bench/run.py --segments` / `bench/sweep.py --n 150`, re-run on the final code.
Raw outputs are `run_*.txt`, `results_*.json` and `sweep_*.{txt,json}` in this directory.

| file | what it is | tuning stance |
|---|---|---|
| `sdls_port.py` | 1:1 port of `arm_teleop/sdls_servo.py` `_loop` + `_cartesian_step`, with `servo_params.yaml` defaults | NOT tuned. It reproduces the code as shipped, quirks included |
| `dls_tuned.py` | adaptive isotropic DLS (Nakamura-Hanafusa / Chiaverini λ(σ_min)), weighted J, uniform speed scaling, velocity-damper joint limits with clamp-and-re-solve, accel limit | grid-tuned on scenarios + 40-episode sweep (`grid.py`, `g1.out`, `g2.out`) |
| `moveit_like.py` | emulation of MoveIt 2 Servo (Humble) `servo_calcs.cpp` / `enforce_limits.cpp` | MoveIt defaults (17 / 30 / ×2 / margin 0.1). Butterworth LPF off (the generous setting, see 3.4) |

## 1. Headline numbers (final runs)

Scenario progress / off (stuck), plus the sweep aggregates:

| scenario | sdls_port | dls_tuned | moveit_like |
|---|---|---|---|
| nominal_translate | 1.021 / 0.047 | 1.000 / 0.002 | 0.988 / 0.002 (stuck .015) |
| nominal_rotate | 1.002 / 0.016 | 1.000 / 0.002 | 1.000 / 0.002 |
| wrist_cross | 1.004 / 0.000 | 0.995 / 0.005 | **0.205** / 0.000 (stuck .64) |
| wrist_lost_dir | 0.771 / **0.443** | 0.840 / 0.153 | **0.000** (stuck 1.0) |
| wrist_lost_dir_exact | 0.334 / **0.912** | 0.468 / **0.461** | **0.000** (stuck 1.0) |
| boot_zero | 0.981 / 0.098, **vel_viol 1, qd 10 rad/s** | 0.971 / 0.015 | **0.000** (stuck 1.0) |
| elbow_stretch | 0.781 / 0.212 | 0.818 / 0.169 | 0.581 / 0.001 (stuck .41) |
| shoulder_pass | 0.980 / 0.185 | 0.845 / 0.081 | **0.000** (stuck 1.0) |
| joint_limit_roll | 0.653 / 0.113 (stuck .225) | 0.890 / 0.176 | 0.583 / 0.000 (stuck .37) |
| random_joystick | 0.742 / **0.495**, drift 0.094 | 0.831 / 0.212 | 0.370 / 0.001 (stuck .61) |
| random_joystick_fast | 0.642 / 0.314 | 0.854 / 0.189 | 0.432 / 0.002 (stuck .50) |
| **sweep** progress mean / p10 | 0.755 / 0.444 | **0.826 / 0.602** | 0.222 / 0.000 |
| **sweep** off mean / p90 / max | 0.476 / 0.844 / **3.006** | 0.190 / 0.364 / 0.440 | 0.001 / 0.002 / 0.005 |
| **sweep** stuck mean | 0.064 | 0.004 | **0.720** |
| **sweep** vel_viol episodes | **31** (all tick-0 margin snap) | 0 | 0 |
| **sweep** drift max | **0.263** | 0 | 0 |
| **sweep** jerky total / qdd p90 | 88 / 322 | 0 / 20 | 75 / 63 |
| lim_viol / NaN | 0 / 0 everywhere | 0 / 0 | 0 / 0 |
| step() p99 | ≤ 1.6 ms (4.4 ms max in sweep under 3x parallel load) | ≤ 1.6 ms | ≤ 1.9 ms |

Reference calibration on the same harness: `pinv_naive` gives progress ≈ 1 but 290–5300
lim_viol ticks and qd up to 1976 rad/s. `dls_baseline` sweep gives progress 0.751, off 0.321 (p90 0.566), jerky 53.

In one line each:
* **MoveIt-like freezes** on this arm. It never produces unwanted motion, but it gives up
  any command whose start pose has unweighted cond(J) > 43. That covers 41 % of joint space and
  includes the boot pose, the shoulder and both lost-direction cases. On top of that,
  `halt_all_joints_in_cartesian_mode` freezes the whole arm whenever one joint sits in its
  0.1 rad margin and the command pushes it further.
* **The SDLS port does not freeze, but it wanders.** Its singular-mode handling itself is good:
  wrist_cross 1.00/0.00. Its limit handling (per-joint scaling, then a per-joint hard clip with
  no re-solve) and its CLIK leash, which keeps pulling after release, give the worst "off"
  (sweep mean 0.48, max 3.0) and the only non-zero drift (0.26 m-eq). The 0.1 rad hard margin
  snaps the boot pose by 0.1 rad in one tick (10 rad/s).
* **The tuned DLS is the strongest baseline**: no freezes, no violations, no drift, smooth.
  Its failures are structural. (i) Isotropic damping plus the LS compromise bends the
  direction near singularities and limits (off ≈ 0.15–0.5 there). (ii) It picks the J4
  branch locally, so when the J4 ±90° limit makes that branch wrong (wrist_lost_dir_exact)
  it ends stuck at 45° off target.

## 2. Methods and math

Notation: `W = diag(1,1,1,L,L,L)` with L = 0.25 m, so `Jw = W J`, `xw = W x`.
`J = U Σ Vᵀ` is the SVD.

### 2.1 sdls_port.py (user's SDLS servo, as shipped)
1. Optional input EMA (alpha = 1, so off). Stick clip (off by default, see 4.1).
2. **CLIK leash.** The reference pose integrates the command: `p_ref += v dt`, `R_ref = exp(ω dt) R_ref`.
   The errors are `e_p = p_ref − p` and `e_o = log(R_ref Rᵀ)`. If |e_p| > 0.05 m or |e_o| > 0.2 rad,
   the reference is dragged along so the error equals the leash. The task velocity is
   `v = v_cmd + 5 e_p` and `ω = ω_cmd + 5 e_o`. The reference persists while the stick is
   released, so pose-holding continues at zero command.
3. **Per-mode SDLS:** `dq = Σ_i f_i (u_iᵀ xw) v_i` with `f_i = σ_i / (σ_i² + λ_i²)` and
   `λ_i² = (1 − (σ_i/σ0)²) λmax²` for σ_i < σ0 = 0.05, otherwise 0. λmax = 0.04, so the peak
   gain is 1/(2λmax) = 12.5.
4. **Uniform clamp** of max|dq| to 1.5 rad/s, which keeps the direction.
5. **Per-joint slow-down zone:** if joint i moves toward a limit that is closer than 0.4 rad,
   `dq_i *= d/0.4`, where d is measured to the URDF limit, not to the margin. This distorts the direction.
6. **Hard clip** of q to `[lower+0.1, upper−0.1]` on every tick, idle ticks included.

### 2.2 dls_tuned.py (adaptive isotropic DLS, as good as plain DLS gets)
* `qd = Jwᵀ (Jw Jwᵀ + λ² I)⁻¹ xw`, computed through the SVD as `Σ σ_i/(σ_i²+λ²) (u_iᵀxw) v_i`.
* λ² = λmax² (1 − (σ_min/σ0)²) when σ_min < σ0, otherwise 0. Tuned values: **σ0 = 0.04, λmax = 0.02**
  (peak gain 25 in the lost direction).
* **Joint limits** use a velocity damper per joint (Faverjon–Tournassoud):
  `qd_i ≤ vmax·clip((d_hi − ds)/(di − ds), 0, 1)` with ds = 5 mrad and di = 0.2 rad, mirrored for the
  lower limit, plus a one-step guard `|qd_i| dt ≤ d − ds`. **Clamp and re-solve:** a joint that would
  break its bound is fixed at the bound, its column is removed, and the remaining joints re-solve the
  residual task with the same DLS (at most 6 passes).
* **Speed:** uniform scaling to 1.5 rad/s, which keeps the direction. **Smoothness:** a symmetric
  joint acceleration limit of 20 rad/s², applied as a uniform blend from qd_prev.
* No pose feedback (CLIK available, `k_clik`, off by default). At zero command it returns q
  unchanged, so drift is exactly 0.

### 2.3 moveit_like.py (MoveIt 2 Servo Humble emulation)
Per tick, with the echoed command as the robot state, as on the real system:
* `delta_x = twist·dt`, with the **unweighted** J at the Link6 origin. Plain pseudo-inverse
  `pinv = V Σ⁻¹ Uᵀ` (JacobiSVD), and `delta_theta = pinv·delta_x`.
* `velocityScalingFactorForSingularity`: u = last column of U, `c0 = σmax/σmin`. Look-ahead
  `q' = q + pinv·(u/100)`; if `c0 ≥ cond(J(q'))`, flip u. `dot = u·delta_x` (> 0 means approaching).
  `upper = 30` when approaching, else `(30−17)·2 + 17 = 43`.
  Humble: if `17 < c0 < upper`, then `scale = 1 − (c0−17)/(upper−17)`; else if `c0 > upper`, then **scale = 0 (halt)**.
  `variant='rolling'` gives the Iron/Jazzy `utilities.cpp` behaviour instead: halt whenever c0 ≥ 30 in either direction.
* `applyJointUpdate`: pos = q + Δθ and vel = Δθ/dt. The optional Butterworth filter is off.
  `enforceVelocityLimits` scales all joints uniformly: `pos −= (1−s)·vel·dt`.
* `enforcePositionLimits`: any joint outside `[lo+0.1, hi−0.1]` whose velocity points further
  out triggers `suddenHalt`. Because `halt_all_joints_in_cartesian_mode = true`, **every** joint
  is reset to the current state.
* Zero command: hold (republish q).

## 3. How each handles singularities and limits

| | sdls_port | dls_tuned | moveit_like |
|---|---|---|---|
| Wrist (J5 = 0) | per-mode: only the a4×a5 mode is damped (gain ≤ 12.5). CLIK leash builds a 0.2 rad error that drives the J4/J6 swing at the speed cap | isotropic λ ≤ 0.02 (gain ≤ 25). Lost mode moves J4/J6 counter-rotating at up to the cap. Healthy modes are barely affected, because λ² = 4e-4 ≪ σ_i² | scales the whole twist by cond(J). Halts at c0 > 30 (approaching) or > 43 (leaving), including when the command does not need the lost direction |
| Elbow (stretch / fold) | damped mode; leash and LS trade orientation for reach | the LS compromise tilts the wrist to push the flange outward (unwanted rotation) | decelerates on cond; at this arm's boundary a joint-margin halt usually comes first |
| Shoulder | per-mode; speed cap makes it lag, leash catches up (progress ≈ 1 but off 0.19) | uniform cap: direction kept but slow (0.82–0.87); J6 counter-rotates J1 | c0 = 110 at start, so it is frozen |
| Joint limits | 0.4 rad per-joint scale zone, then hard clip at 0.1 margin, **no re-solve** | velocity damper, then clamp and re-solve the remaining joints (LS) | **halt all joints** when one joint in the margin is pushed outward |
| Velocity | uniform clamp before the zone (but the margin snap gives 10 rad/s on tick 0) | uniform clamp + 20 rad/s² accel blend | uniform `enforceVelocityLimits` |

### 3.4 Measured side variants (not the headline)
* MoveIt with the **Butterworth LPF on (coeff 2)**: the command is echoed back as the state, so the
  position IIR has steady-state gain 2/(2+c) = **0.5**. Nominal progress drops to 0.500 and the sweep
  to progress 0.134 / stuck 0.674 (`diag_moveit_lpf2*.txt`). This explains why "MoveIt felt sluggish"
  when its own command was the only state.
* MoveIt **rolling variant**, where c0 ≥ 30 halts in both directions: sweep progress 0.195, stuck 0.770.
* **SDLS ablations** (60-episode sweep subset, `sdls_attrib.out`): sweep off was 0.473 as shipped,
  0.426 without the CLIK leash, and 0.339 with no leash, no zone and margin 0 (vel_viol also goes away).
  That is still 2× DLS-tuned (0.17). The remaining gap is the per-joint clip without re-solve plus
  no accel limit (jerky 59).

## 4. Tunables (final defaults baked into make_solver)
* **sdls_port**: σ0 0.05, λmax 0.04, char_length 0.25, max_joint_speed 1.5, joint_limit_margin 0.1,
  joint_limit_scale_zone 0.4, pose_feedback on, k_pos = k_ori = 5, leash 0.05 m / 0.20 rad,
  smoothing_alpha 1.0. `clip_stick=False` (see 4.1).
* **dls_tuned**: L 0.25, σ0 0.04, λmax 0.02, jl_ds 0.005, jl_di 0.20, acc_max 20, k_clik 0.
  The grid (σ0 0.03–0.12 × λmax 0.015–0.05 × di 0.1–0.35 × acc 0/10/20 × CLIK k 0/2/5) is very flat:
  total score 1.01–1.25. λmax < 0.02 adds jerky ticks, λmax > 0.03 loses progress, and CLIK adds off
  (+0.01–0.02) without helping progress.
* **moveit_like**: lower 17, hard_stop 30, leaving multiplier 2, joint_limit_margin 0.1, halt_all true,
  lpf_coeff 0, variant 'humble'.

### 4.1 Fidelity notes / deliberate choices
* SDLS stick: the original clips each normalised stick component to ±1, which is 0.15 m/s / 0.5 rad/s.
  The bench sends physical units, so the twist is fed through unclipped. This is equivalent to raising
  max_linear/rotational_speed, and it matters only for random_joystick_fast. Set `clip_stick=True` to clip.
* The SDLS margin snap is **reproduced, not fixed**. `initial_positions` in the yaml is all zeros,
  which is inside the 0.1 rad margin for J2 (upper 0) and J3 (lower 0). That is the boot_zero vel_viol
  and all 31 sweep vel_viol episodes (`diag_sweep_sdls_port.txt`: 31/31 only on tick 0, and every one
  has q0 inside the band).
* MoveIt Humble: the band/halt comparison uses the direction-dependent `upper` threshold, as in the
  PR #620 code. An earlier reading in this directory used "scale 1 while leaving between 30 and 43";
  it is kept as `variant='humble_quirk'` but is not the default. Collision checking, drift dimensions,
  stale-command handling and the look-ahead's side effect on `current_state_` are omitted.

## 5. Failure mechanisms, scenario by scenario (the main contribution)

Traced with `diag_trace.py <solver> <scenario|sweep:i> [every]`, `diag_sweep.py` and `diag_moveit_status.py`.

Facts about this arm that drive everything:
(a) The unweighted cond(J) is > 17 in 74 %, > 30 in 53 % and > 43 in 41 % of uniformly sampled
joint space. Even well-conditioned poses (weighted σ_min > 0.08) have cond 8.7–20 (median 11.5, p90 16.4).
(b) J4/J5/J6 have only ±90°, and with the 0.1 rad margins only ±84°. A lost-direction escape needs a
~90° J4 swing, so it hits the margin/limit.
(c) J5 sits near −90° in many ordinary poses (the READY pose needs J5 to tilt further on +z/+x),
so the J5 limit is active much of the time in random driving.

### 5.1 MoveIt-like
* **wrist_cross 0.205, stuck 0.64.** The command (rotation about a5) is perfectly feasible and
  orthogonal to the lost a4×a5 axis. But MoveIt scales the whole twist by proximity (cond) and does not
  check whether the command needs the lost direction. `dot(u, Δx) ≈ 0`, so the approaching/leaving
  decision is noise. It took "leaving" on 97 % of ticks, so the scale is `1 − (c−17)/26`. That scale
  goes to 0 as c → 43, so J5 creeps from 0.5 to 0.18 and asymptotically stops (Zeno deceleration).
  Had it said "approaching", it would have hard-halted at c = 30 instead. Either way it never crosses.
* **wrist_lost_dir / _exact / boot_zero / shoulder_pass 0.000, stuck 1.0.** Start cond is 228 /
  1e5 / 1e17 / 110, all > 43, so `HALT_FOR_SINGULARITY` on every tick, for **any** command direction
  (in Humble, leaving above 43 also halts). The arm cannot leave its own boot pose. Sweep: all 65/150
  episodes starting at cond ≥ 43 have progress 0.000 and stuck 0.985.
* **elbow_stretch 0.58, stuck 0.41.** The ramp 17→30 starts at q3 ≈ 2.2. Then J5 reaches its margin
  (−1.471) while the wrist tilts to keep orientation, so `JOINT_BOUND` with halt_all freezes **every**
  joint at q3 = 2.35, far from the stretch at 2.97 (smin 0.066). The +z slide segment gets 0.000 because it still
  pushes J5 outward. The inward segment works (0.974) because J5 then moves away from its limit. Stops
  are instantaneous (qdd 92 rad/s², 2 jerky ticks).
* **joint_limit_roll 0.58.** J6 enters its 0.1 rad margin, all joints halt (correctly, no off), and
  the "+z while still rolling" segment is fully frozen (0.000), because halt_all blocks the feasible +z too.
* **random_joystick 0.37 / fast 0.43.** `JOINT_BOUND` covers 61 % of commanded ticks (J5 parked at
  −1.47, so any command needing more −J5 freezes all joints). Fast also has 16 % singularity halt.
  Halts cause 7–15 jerky ticks (qdd up to 150).
* **nominal_translate stuck 0.015.** J5 crosses −1.47 at the end of +z, which gives a one-tick
  halt_all and a 41 rad/s² jerk.
* **Sweep:** progress 0.222, stuck 0.720, off 0.001. When it moves, it moves exactly right (pinv),
  but mostly it does not move.
* *Fundamental:* the thresholds are on the unweighted cond, which mixes m and rad, and on proximity,
  not on what the command needs. halt_all turns one joint's limit into a whole-arm stop. With ±90° wrists
  and a singular boot pose, this design cannot be tuned into a usable joystick servo for this arm. Raising
  the thresholds just becomes pinv, which explodes (see pinv_naive).

### 5.2 SDLS port (user's servo)
* **wrist_cross 1.00/0.00.** This is where SDLS is right: only the collapsing mode is damped, and the
  command lies in the healthy modes, so it keeps full speed through J5 = 0.
* **wrist_lost_dir 0.77 / off 0.44, qdd 27.5; release-segment off 0.83, drift 0.010.** At σ = 0.0035
  the damped gain is about 2.2, so the first 0.3 s achieves only 14–18 % of the command. The CLIK
  reference runs ahead and hits the 0.2 rad leash, and `k_ori·0.2 = 1 rad/s` of feedback then drives
  J4/J6 counter-rotation at the 1.5 rad/s cap. That escape works, but it is driven by an error vector,
  not the stick direction, so off is 0.4–1.0 during the swing. J4 (1.471) and J6 (−1.471) then hit
  their margins, and J5's 0.4 rad slow zone stalls J5 too. The leash error can no longer be served by
  the wrist, so the arm uses q2/q3 for it (unwanted translation). After release the leash keeps pulling
  toward an unreachable reference (motion at zero stick).
* **wrist_lost_dir_exact 0.33 / off 0.91.** At σ = 0 exactly, the SVD sign picks the +J4 swing. From
  J4 = 0.8, that branch needs J4 = 2.37 > 1.47, so it stops at the margin with a5 ~45° from the required
  axis. The remaining leash error is mostly orthogonal to the command, hence off 0.91.
* **boot_zero vel_viol 1, qd 10 rad/s, qdd 1000.** The hard clip to [lo+0.1, hi−0.1] snaps J2 0 → −0.1
  and J3 0 → +0.1 on the first tick. After that it tracks (0.91–1.01), but J2/J3 sit inside the 0.4 rad
  scale zone, and the per-joint scaling bends the direction (off 0.12–0.17 on segments 3–5).
* **elbow_stretch 0.78 / 0.21, stuck 0.05.** On the way out, J5 enters its zone and stops at the −1.471
  margin. The wrist cannot keep the orientation, so the leash error rises and the remaining joints mix
  rotation and translation (off 0.66–1.06 around t = 2.2–2.4 s). At full stretch (q3 ≈ 2.97,
  σ ≈ 2e-4) the radial mode's gain is about 0, so in the inward segment the first 0.4 s give only
  15–48 % progress (seg 2: 0.84 / 0.23) until the leash error and the motion away from σ ≈ 0 build up.
  It does not stick permanently.
* **shoulder_pass 0.98 / 0.19.** J1 would need 5 rad/s. The uniform cap slows it, and the leash then
  repays the lag (progress ≈ 1) with an error-driven, not stick-driven, direction (off 0.12–0.25).
* **joint_limit_roll 0.65, stuck 0.225.** J6 is slowed linearly once it is within 0.4 rad of the URDF limit
  (from 1.17 rad) and stops at the margin (1.471), 0.1 rad early. In the "+z while rolling" segment (0.57 / 0.50), J6's share is zeroed by
  the zone/clip, but the other joints still execute their part of the coupled solution, plus the
  orientation leash error, so there is unwanted motion.
* **random_joystick off 0.50, drift 0.094; sweep off 0.48 (max 3.0), drift max 0.26, jerky 88.**
  The worst episode is sweep #137. J3 is pinned at its margin (3.391), and because the zone factor uses
  the distance to the URDF limit, not the margin, SDLS keeps requesting dq3 ≠ 0. The clip removes it
  but the other five joints still move, so the EE moves **3–4× the commanded speed in wrong directions**
  for 2 s, and the leash adds its own correction. After release the leash keeps pulling (drift). The
  ablation shows the clip without re-solve is the largest single cause and the leash the second.
* *Fundamental:* the per-mode damping is fine. The joint-limit layer works joint by joint, after the
  solve and outside it, and the leash turns any unachievable command into persistent, off-direction
  motion that continues after the stick is released.

### 5.3 DLS tuned
* **wrist_cross 0.995 / 0.005.** It passes through. λ ≤ 0.02 only touches the collapsing mode in
  practice, and the command is not in it.
* **wrist_lost_dir 0.84 / 0.15.** The damped gain of 25 lets J4/J6 swing at the cap within about
  0.5 s. J4 heads to +90°, which fits from J4 = 0. Off 0.15 comes from the transient, where the damped
  solution mixes in the other modes while σ is small.
* **wrist_lost_dir_exact 0.47 / 0.46 (persistent).** The branch problem is the same as for SDLS, but
  without the leash noise. J4 swings + from 0.8 and reaches its limit (1.566) after about 0.77 rad
  instead of the 1.57 rad needed. Clamp and re-solve then gives the least-squares best fit with J4
  frozen, which rotates about an axis ~45° off. So progress ≈ 0.5 and off ≈ 0.5 for the rest of the
  segment. A local Jacobian method has no information that the −J4 branch (to −0.77) fits the limits.
  This is fundamental for any instantaneous DLS/SDLS.
* **boot_zero 0.97 / 0.015.** Good. Damping handles the exactly singular start, with no snap (the
  velocity damper only blocks motion into the limit). Segment 3 (rotate about world Z) gives 0.88 / 0.05
  during the J4 swing.
* **elbow_stretch 0.82 / 0.17.** Beyond reach, the LS compromise tilts the wrist (J5 +0.33 rad/s) to
  push the flange 0.189 m outward. That is an unwanted rotation (segment off 0.48 while pinned at the
  boundary). On the way back (segment 2: 0.90 / 0.06), σ_rad ≈ 3e-4 gives a gain of about 0.75 for
  ~0.2 s, then full speed. A brief hesitation, not a stick.
* **shoulder_pass 0.85 / 0.08.** J1 is at the speed cap (1.35–1.5 rad/s) and J6 counter-rotates it.
  Uniform scaling keeps the direction, so it is slower but mostly straight. The residual off comes from
  damping at σ ≈ 0.013.
* **joint_limit_roll 0.89 / 0.18.** The velocity damper stops J6 exactly at the limit, then clamp and
  re-solve lets J1/J4/J5 approximate the roll (LS), so off 0.13. The "+z while rolling" segment is
  0.73 / 0.44.
* **random / sweep off ≈ 0.19–0.21.** Mostly joint limits: J5 sits at −1.566 for long stretches (see
  the random trace). With one joint clamped only 5 DOF remain, and the LS projection gives
  `off/along = tan(angle to range)` ≈ 0.5 on those segments. Off grows with start ill-conditioning:
  0.15 for start cond < 17, 0.22 for cond > 43.
* *Fundamental:* isotropic damping plus LS means that whenever the command is not fully achievable
  (lost direction, boundary, clamped joint), the result is the closest achievable direction, which is
  off-axis. Nothing prefers "slow down" over "bend". Branch choice is local. There is no anticipation
  of the J4 limit.

## 6. Known weaknesses summary (what a new candidate must beat)
1. Lost wrist direction with the J4 limit active (wrist_lost_dir_exact): best baseline 0.47 / 0.46.
   Needs non-local reasoning (pick the J4 swing that fits the limits, e.g. from closed-form wrist IK).
2. Direction fidelity at limits and boundaries: DLS off 0.17–0.19, SDLS off 0.2–0.5. Candidates should
   slow down instead of bending.
3. Starting in or near singularities: MoveIt cannot start (0 progress for 41 % of joint space). The
   SDLS port snaps the boot pose.
4. Drift at zero stick: only the SDLS leash drifts (up to 0.26).
5. Smoothness: MoveIt's halts and the SDLS clip/zone give qdd 60–1000 rad/s². DLS with the accel
   limit gives 20 and 0 jerky ticks.

## 7. Production / C++ / ROS 2 notes
* All three are about 100–250 LOC of numpy. Cost per tick is one 6×6 SVD plus FK/J (MoveIt-like adds a
  second SVD for the look-ahead). Measured p99 is 0.8–1.9 ms in Python with no contention. In C++ with
  Eigen (JacobiSVD 6×6 ≈ 5–10 µs) all three run in < 50 µs.
* C++ port effort: DLS-tuned is about 1 day (≈ 200 LOC with Eigen, plus a parameter struct). The SDLS
  port is the same. MoveIt-like needs no port: it *is* moveit_servo; use the real package if wanted
  (Humble config: `lower_singularity_threshold`, `hard_stop_singularity_threshold`,
  `leaving_singularity_threshold_multiplier`, `joint_limit_margin`, `halt_all_joints_in_cartesian_mode`,
  `low_pass_filter_coeff`).
* ROS 2: a 100 Hz wall timer, a `TwistStamped` subscriber with a command timeout, a `JointState`
  publisher (the open-loop integrated command), and a status topic. KDL or Pinocchio for FK/J in C++.
  No QP solver is needed for these baselines. A QP (OSQP) would be the natural fix for the
  "bend vs slow" problem, but that belongs to a new candidate, not a baseline.
* If the DLS baseline were shipped as-is: keep the accel limit, keep the velocity damper (not a hard
  clip), and never seed from inside a limit margin.

## Files
`sdls_port.py`, `dls_tuned.py`, `moveit_like.py` (solvers). Final runs: `results_*.json`, `run_*.txt`,
`sweep_*.json`, `sweep_*.txt`. Diagnostics: `diag_trace.py`, `diag_sweep.py` (+ `diag_sweep_*.txt`),
`diag_moveit_status.py`, `diag_cond.py`, `grid.py` / `tune.py` (+ `g1.out`, `g2.out`, `sdls_attrib.out`),
`diag_moveit_lpf2*.txt`, `diag_moveit_rolling_sweep.txt`, `ref_*.txt`.
