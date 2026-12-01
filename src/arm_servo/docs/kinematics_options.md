# dicerox Cartesian joystick servo: kinematics options and decision

## Bottom line

**Build a constrained-QP velocity servo, starting from `qp_dik`, and add seven targeted grafts (mostly taken from the other candidates; see "Recommended design").** Each tick, `qp_dik` solves one 8-variable QP: joint velocity, plus separate slow-down scales for translation and rotation, with hard bounds on position, velocity, acceleration and an elbow keep-out zone. It was the only candidate all three judges ranked first. It was also the only one with no permanent freeze and no stall whose outcome depends on how long the stick was held.

Verified numbers for `qp_dik`:
- Holdout progress/off: 0.784/0.139, against 0.630/0.268 for the bench DLS.
- Seed-77 sweep: 0.824/0.146 with stuck 0.017.
- Zero limit, velocity or NaN violations, including a 24k-step fuzz at exact singularities and limits.

Its remaining problems are listed below; each is a bounded add-on, not a redesign:
- the wrist swing does not scale with the stick, so small sticks whip the wrist;
- the tool creeps when a joint is pinned;
- the J4 branch is chosen locally;
- it cannot escape the folded boot corner.

Do not expect any solver to remove the singularities. On this arm a lost wrist direction costs about 1 s of reconfiguration: `wrist_lost_dir_exact` tops out at about 0.82 for every candidate. The boot corner is the least-solved problem: random driving from q=0 gives `qp_dik` 0.54, against 0.79 for plain DLS.

## Why singularities cannot be "solved away" here

With 6 joints and a 6-D task there is no redundancy. At a singular q, rank(J) < 6, and the twist component along the lost singular direction cannot be produced by any finite joint velocity. A solver can only choose what to do with that component:
- **Bend:** substitute the nearest achievable direction. DLS/SDLS do this, and it shows up as "off".
- **Slow or stop:** scale the command down. MoveIt does this, and it shows up as "stuck".
- **Reconfigure:** run null motion first, then track.

The three singularity families on this arm:

1. **Wrist (J5 = 0).** The lost direction is rotation about a4×a5. The only recovery is J4/J6 counter-rotation. J4 needs up to 90°, which takes about 1.05 s at 1.5 rad/s, before J5 can carry the rotation. Because J4/J5/J6 are limited to ±90°, a wrist flip is never available, and choosing the wrong J4 direction dead-ends at a limit.
2. **Elbow at full stretch (q3 ≈ 2.9727).** This is the workspace boundary: outward motion is truly impossible. The danger is creeping past q3* onto the far elbow branch, where "inward" then drives J3 into its 3.49 limit.
3. **Shoulder (wrist centre on the J1 axis).** A lateral command would need unbounded J1 speed.

About 39% of joint space has weighted σ_min < 0.03. The boot pose q=0 is the worst case: it is exactly wrist-singular (cond = ∞), and J2 = 0 and J3 = 0 both sit on their limits next to a folded elbow. So the real design choice is not how to damp. It is: **per lost direction, slow down or reconfigure (never bend), and pick the reconfiguration branch non-locally.** Separately, on a pinned joint, a 6-DOF arm can only choose between stopping and deviating.

## Comparison (all numbers verified: visible re-runs matched authors exactly; holdout and seed-77 sweep were run by independent verifiers)

p/o/s = progress / off / stuck. Ideal is 1 / 0 / 0. "Visible" and "holdout" are unweighted means over the 11 visible and 7 holdout scenarios. Elbow inward = visible `elbow_stretch` segment 2 / holdout `reverse_at_boundary` inward segment after a 6 s push. Boot = visible `boot_zero` / holdout `random_holdout_boot` (30 s of random stick from q=0).

| Approach | How (one line) | Visible p/o/s | Holdout p/o/s | Sweep77 p/o/s | wrist_lost_dir / _exact | Elbow inward | Boot | Worst verified failure | Complexity |
|---|---|---|---|---|---|---|---|---|---|
| **MoveIt 2 Servo (Humble emulation)** | Unweighted pinv; scale by cond 17→30, halt above 43; halt all joints at the joint margin | 0.378 / 0.001 / 0.595 | 0.251 / 0.000 / 0.735 | 0.269 / 0.001 / 0.670 | 0.000 / 0.000 (halted) | 0.974 / 0.973 | 0.000 / 0.000 | Permanently frozen at q=0: cond > 43 in 41% of joint space. Stalls on a *feasible* wrist crossing (0.205) | It is moveit_servo |
| **SDLS port (your arm_teleop)** | Per-mode SDLS + CLIK leash + per-joint clip to the margin with no re-solve | 0.810 / 0.258 / 0.062 | 0.731 / 0.282 / 0.090 | 0.786 / 0.460 / 0.056 (19 vel_viol eps) | 0.771/0.443 · 0.334/0.912 | 0.844 / 0.801 | 0.981 (10 rad/s snap) / 0.819 / off 0.412 | Snaps J2/J3 by 0.1 rad in one tick at power-on with zero stick (qdd 1000). Off up to 3.07 (sweep) and 4.28 (one segment). Release drift up to 0.35 | ~250 LOC, 1 day C++ |
| **DLS tuned (best baseline)** | Adaptive isotropic DLS + velocity damper with clamp-and-re-solve + 20 rad/s² accel limit | 0.865 / 0.133 / 0.000 | 0.694 / 0.243 / 0.012 | 0.842 / 0.186 / 0.002 | 0.840/0.153 · 0.468/0.461 | 0.897 / **0.333** | 0.971 / 0.592 | After a push longer than 3 s, q3 slips past stretch onto the far branch. After a 10 s push, inward stick does nothing for 15 s (parked at the J3 limit). Picks the wrong J4 branch at J5=0 | ~200 LOC, 1 day |
| dls_baseline (bench reference) | Simple adaptive DLS | 0.741 / 0.231 / 0.023 | 0.630 / 0.268 / – | 0.781 / 0.299 / 0.032 (70 jerky) | 0.48/0.27 · 0.40/0.61 | – / 0.245 | 0.86 / 0.794 | Bends everywhere (sweep off_max 2.09) | – |
| **qp_dik** ★ | 8-var QP: [qd, s_lin, s_ang], hard pos/vel/acc/elbow boxes, "slow, don't bend" slack, gated J4/J6 swing bias | 0.895 / 0.077 / 0.008 | **0.784** / 0.139 / 0.019 | 0.824 / 0.146 / 0.017 | 0.843/0.136 · 0.822/0.053 | 0.972 / 0.937 | 0.985 / 0.536 | Holding a roll into the J6 stop creeps the tool 124 mm in 10 s. A 1–10% stick at a straight wrist whips J4/J6 at 1.45 rad/s. Trapped in the folded boot corner | ~405 py lines, ~33 params; C++ 400–500 LOC, 2–3 days; p99 1.4 ms |
| **fwd_dynamics** (FZI-style) | Joints as a virtual mass pulled by a Cartesian spring; one SPD implicit-Euler solve per tick + J4/J6 potential | 0.893 / 0.078 / 0.013 | 0.758 / 0.166 / 0.019 | 0.825 / 0.155 / **0.010** | 0.860/0.145 · 0.824/0.061 | 0.978 / **0.210** | 0.991 / 0.617 | Elbow flips branch on reversal after a 5–8 s push (inward 0.13–0.22, ~2.5 s stall). A 1e-6 stick at q=0 lurches the tool 7 mm / 1.5°, and taps ratchet it ~2 cm (invisible to run.py). One NaN poisons its state | 240+80 lines, ~25 params; C++ 1–2 days; p99 1.1 ms |
| **null_escape** | SDLS + probe-steered null-motion escape along ±v_k + ratio cap + SNS at limits | 0.899 / 0.061 / 0.116 | 0.697 / 0.082 / 0.232 | 0.791 / 0.102 / 0.140 | 0.841/0.141 · 0.809/0.041 | 1.146 / 0.977 | 0.994 / **0.807** | Freezes on a gentle stick: slow_fine 10% gives 0.005 for 3 s; ≤30% stick near the wrist gives 0.00. Shoulder + straight wrist lateral gives 0.00. Zero twist stops a joint in one tick (147 rad/s²). Memory leak | ~430 lines, ~31 params; C++ 2–3 days; p99 ~2 ms |
| **nlp_pose** | Box-constrained Gauss-Newton on the exact FK residual + null-space pull toward a 0.25 s lookahead Pieper IK | 0.879 / 0.066 / 0.019 | 0.685 / 0.102 / 0.070 | 0.784 / 0.123 / 0.036 | 0.813/0.146 · 0.813/0.037 | 0.996 / 0.972 | 0.987 / 0.413 | Any stick, even 2% noise, swings J4/J6 at full speed: 11.6 rad of joint travel in 5 s for 3 mm of tool motion. Hidden ~5% deadband. Starts inside the elbow band freeze (0.017) | 512 lines; C++ 800–1000 LOC; p99 6–7 ms |
| **analytic_ik** | Exact closed-form spherical-wrist IK on a leashed target, line search along the command, gates, null-motion reconfiguration | 0.864 / 0.045 / 0.078 | 0.621 / **0.043** / 0.176 | 0.712 / **0.079** / 0.122 | 0.786/0.122 · 0.811/**0.005** | 0.997 / 0.976 | 1.000 / **0.261** | Undrivable from boot (−x, −z, −wy exactly 0). Cliff: a roll 1° off the feasible axis drops from 1.000 to 0.163 with a 90° wrist whip. chatter_wrist 0.151 with 9 J4 reversals | 653 lines, most branches; C++ 3–5 days; p99 up to 7.8 ms |
| **decoupled_wrist** | J1–3 drive the wrist-centre velocity, J4–6 drive orientation; exact coupling solve; per-mode time scaling; kappa blend | 0.866 / 0.066 / 0.070 | 0.624 / 0.076 / 0.214 | 0.803 / 0.123 / 0.106 | 0.801/0.128 · 0.800/0.028 | 0.958 / 0.926 | 0.973 / 0.518 | **Permanent freeze** within 0.7 mrad of stretch (stretch_wrist_combo seg0 0.000) and on the exact shoulder axis. Boot yaw translates the tool 13–16 cm | ~400 lines numpy; C++ 2–3 days; p99 ~1.75 ms |

Cross-cutting holdout tests:
- **chatter_wrist** (stick wiggle along the lost axis): qp_dik 0.793 and fwd_dynamics 0.805 swing once and then track. null_escape scores 0.438; analytic_ik 0.151, nlp_pose 0.125 and decoupled_wrist 0.111 thrash or stall. DLS-tuned scores 0.305.
- **wrist_cross** (feasible path through J5=0): 1.000 for every new candidate.

Judge scores (operator / hardware safety / engineering):

| Candidate | Operator | Hardware safety | Engineering |
|---|---|---|---|
| qp_dik | 7.2 | 7.0 | 8.0 |
| fwd_dynamics | 6.0 | 5.5 | 7.0 |
| null_escape | 5.8 | 5.5 | 4.5 |
| nlp_pose | 5.3 | 4.5 | 5.5 |
| decoupled_wrist | 4.4 | 6.5 | 5.0 |
| analytic_ik | 3.8 | 5.0 | 4.0 |

## Options in brief

**MoveIt 2 Servo (Humble; the Jazzy rewrite uses the same singularity logic).**
- How it works: speed is scaled by the unweighted condition number and the arm halts above 43; one joint inside its margin halts all joints.
- This arm has cond > 43 in 41% of joint space, including q=0, the shoulder pose and every lost-direction start, and there is no way out of a halt.
- Measured: sweep stuck 0.67. A *feasible* wrist crossing creeps to a stop at J5 = 0.18 (0.205). Halts are velocity steps (qdd up to 150, 75 jerky ticks in the sweep).
- When it does move, off is about 0.
- Verdict: this is exactly the freezing you saw, and it cannot be tuned out. Raising the thresholds turns it back into pinv, which explodes.

**SDLS port (your `sdls_servo.py`, line-for-line).**
- Per-mode damping itself is fine: wrist_cross 1.004/0.000.
- Failure 1: the every-tick clip to [lo+0.1, hi−0.1] snaps the boot pose by 0.1 rad with zero stick (10 rad/s, 1000 rad/s²). Your real node does this at power-on.
- Failure 2: the post-solve per-joint clip has no re-solve, so a pinned joint's share of the motion vanishes while the other joints run the coupled solution. Combined with the CLIK leash steering along the error vector, this gives off up to 3.07 in the sweep and 4.28 in one segment.
- Failure 3: release drift up to 0.35.
- Verdict: your singularity problems came from the clip and the leash, not from SDLS itself.

**DLS tuned.**
- The strongest baseline: zero violations, drift and jerk; sweep 0.842/0.186.
- It bends rather than slows near the wrist: chatter 0.305/0.339, slow_fine 0.47/0.49.
- It picks the J4 branch locally, which dead-ends at the J4 limit (wrist_lost_dir_exact 0.468/0.461, persistent).
- Critical: after an outward push longer than 3 s, q3 creeps to 2.976, past stretch, and inward stick then drives J3 to 3.486 and parks it there (inward 0.06 after a 10 s push).
- A zero twist stops in one tick (qdd 59).
- Verdict: acceptable only as a fallback, and only with an elbow-branch latch added.

**qp_dik (recommended core).**
- How it works: it minimises weighted tracking error plus a penalty for slowing down. Each slack s ∈ [0, 1] scales the translation or rotation command along its own direction, so an infeasible group is dropped or slowed instead of bent.
- Hard bounds: a sqrt braking damper at each limit (8 rad/s²), the velocity cap, a 20 rad/s² acceleration box, and a one-sided 0.10 rad elbow keep-out zone. It uses an in-file exact Goldfarb-Idnani solver (0 failures in 18.8k solves).
- Release decays inside the acceleration box. Drift is at most 1.1e-4.
- The NEO σ-damper was tested and rejected: it turns the wrist singularity into a wall (wrist_cross 1.00 → 0.30).
- Verified defects:
  - u_pow=0 leaves rho at 0.5, so the tool creeps about 2 cm/s while a roll is held into the J6 stop;
  - the swing rate is constant at 1.45 rad/s (slow_fine qd_pk 1.454, against 0.040 for DLS);
  - boot-corner trap (0.536);
  - boot yaw translates the tool about 11 cm.
- Verdict: the right structure. It is the only design where FCL collision rows, a TCP frame and per-motor limits fit in without re-architecting.

**fwd_dynamics (FZI cartesian_controllers style).**
- Best stuck figure (0.010) and the gentlest accelerations (≤15 rad/s²); cheapest to run and port.
- Its own author shows it is mathematically DLS with inertia-weighted damping plus momentum, so it adds no capability beyond DLS.
- Pure FD has Jᵀ F = 0 exactly along the lost wrist axis (0.30 without the added wrist potential).
- Verified defects: the elbow branch flip depends on push duration (holdout inward 0.210); the limit potential switches on at any nonzero stick, giving a 7 mm lurch at q=0; the wrist swing ignores stick magnitude; the momentum state complicates measured-q feedback.
- Verdict: runner-up, with nothing unique to borrow.

**null_escape.**
- A two-sided FK/J probe picks the escape sign by second-order progress, the σ-slope and joint headroom. This is the only general mechanism that handles exact stretch (inward 1.00) and the exact shoulder (0.95), and it is the only candidate that drives well from boot (0.807/0.108).
- Its "slow, don't deviate" ratio cap freezes the arm under gentle input: the escape speed is quadratic in the stick, so slow_fine scores 0.005 and a ≤30% stick near the wrist scores 0.00.
- Its slope gate checks only the escaped mode, so on the shoulder curve with a straight wrist it spins J4/J6 to their limits for 0.00 progress.
- It stops in one tick on a zero twist (147 rad/s²) and has about 31 heuristic parameters.
- Verdict: donor of the escape probe and the boot-corner SNS behaviour; not a base.

**nlp_pose.**
- The exact FK residual gives zero orientation drift, and it has the best boundary behaviour (stretch_wrist_combo 0.907, inward 0.972).
- Its own ablation shows the nonlinear iterations add nothing (n_iter=1 is within 0.01). All escape ability comes from the lookahead Pieper IK pulled in the null space.
- That pull fires at full speed for any stick of 1e-7 or more, so stick noise whips the wrist.
- An undisclosed n_floor drops sticks below about 4.5% (linear) / 5.5% (angular).
- random_holdout_boot 0.413; p99 6–7 ms.
- Verdict: donor of the lookahead-IK idea, which needs proper gating.

**analytic_ik.**
- Exact closed-form IK, IK(FK(q)) = q to 1e-12 including J5=0, and the lowest off of any candidate (holdout 0.043).
- As a servo it is the worst operator experience. Exact IK demands a large J4 jump for a tiny lost component, so a 1° tilt toward the lost axis gives 0.163 progress with a 90° whip. ±y at J5=0 gives 0.148 against DLS 0.867.
- From boot it is undrivable (0.261, stuck 0.44); p99 7.8 ms.
- Verdict: keep the IK as a component (branch advisor, unit-test oracle, go-to-pose), not as the servo.

**decoupled_wrist.**
- Uses a block-triangular split at the wrist centre plus an exact 3×3 coupling solve, so a lost wrist axis never disturbs translation.
- Lost-axis steering speed scales with the lost demand: 1% and 0.1% sticks track at 1.000/0.000.
- It has a deterministic, limit-aware J4 tie-break. Its only state is qd_prev, the easiest to resync from encoders.
- Verified defects:
  - modes below σ_floor are simply dropped, causing a permanent freeze within 0.7 mrad of stretch and on the exact shoulder axis;
  - steering is disabled whenever any joint is pinned, so boot yaw sweeps the tool 13–16 cm and sweep episodes 8 and 147 are about 98% stuck.
- Verdict: donor of the steering law, the tie-break and the coupling solve.

**Off-the-shelf (survey; numbers from the surveyor's runs, not independently verified).**
- KDL `ChainIkSolverVel_wdls` behaves like your old DLS: off 0.34, lost-direction exact 0.43/0.92 off.
- KDL `pinv_givens` explodes (1044 jerky ticks).
- pink/mink, Drake DiffIK and FZI either damp (and bend) or α-scale (and stall). None reconfigures toward a lost direction.
- Reuse KDL or Pinocchio for kinematics and eiquadprog/OSQP for the QP in C++, nothing more.

## Recommended design: qp_dik core + targeted grafts

| # | Mechanism | Source (file) | Fixes / evidence |
|---|---|---|---|
| 1 | **Core QP**: x = [qd, s_lin, s_ang]; cost ‖W(J qd − S v − k_fb e)‖² + ρ‖Wv‖²(1−s)² + weak SDLS; hard bounds = 0.995·vmax ∩ braking damper ∩ acceleration box ∩ elbow keep-out ∩ (limit−q)/dt. Goldfarb-Idnani dual active set (eiquadprog in C++). Reference advances by J·qd (beta_ref = 1), leash 1 cm / 0.04 rad. Release = solve with v = 0 inside the acceleration box | `cands/qp_dik/solver.py` | Best holdout progress (0.784) and sweep stuck (0.017); 24k-step fuzz clean; no instant stops |
| 2 | **Stop, don't creep, at a pinned joint**: u_pow > 0, or force ρ → 0 once unwanted/along > 1 | qp_dik (verifier fix) | J6-stop creep of 124 mm / 10 s → stop |
| 3 | **Swing rate ∝ lost demand**: null rate = clip(\|ω_n\| / (\|sin q5\|·w_ref), 0, 1)·v_sw, ramped in with stick magnitude, no hard floor. Hysteresis plus a minimum dwell on the branch | `cands/decoupled_wrist/solver.py` (steering scaling) | Removes the 1.45 rad/s whip for 1–10% sticks (qp_dik, nlp_pose, analytic_ik, fwd_dynamics) without null_escape's freeze |
| 4 | **Non-local, limit-aware J4 branch**: for d = ±1, compute the J4 rotation aligning a5 with the commanded tilt line (mod π) and the fraction of it that fits *both* the J4 and J6 limits. Choose smallest residual, then smaller rotation, then +1. Target J4 from the exact wrist IK. Enters the QP only as the existing soft cost on n0 = (e4 − e6)/√2. **Keep steering on while other joints are pinned** | `decoupled_wrist._steer_plan` + `cands/analytic_ik/solver.py` (SphericalIK) | Avoids the DLS/SDLS wrong-branch dead end (0.47/0.46) and decoupled's pinned-joint steering bug (boot yaw 13–16 cm) |
| 5 | **Exact arm/wrist coupling** for the wrist demand instead of qp_dik's damped 3×3 | `decoupled_wrist._decoupled` | A J4/J6 swing must not translate the tool (qp_dik boot yaw ~11 cm) |
| 6 | **Elbow branch safety**: q3* = 2.97289 from the URDF (golden-section search on reach); keep the one-sided keep-out band and never let a sustained push cross q3*; if q0 or a resync lands inside the band, re-centre at bounded speed toward the near side. For exact-stretch / exact-shoulder starts, use null_escape's two-sided probe (second-order progress + σ-slope gate, extended to *all* near-singular modes) | qp_dik band + decoupled q3* + `cands/null_escape/solver.py` (`_probe`) | DLS-tuned and fwd_dynamics branch flips; decoupled stretch freeze; nlp_pose ep 8 freeze; null_escape shoulder trap |
| 7 | **Boot-corner unfold** (new; no candidate solves it): when J2 or J3 sits on its stowed limit and s_lin or s_ang < ~0.3 with the stick active, add a low-weight posture cost pulling J2/J3 off the limits along the commanded direction, capped well below vmax. Fallback if insufficient: null_escape's SNS re-solve that keeps escape self-motion, at the permissive setting (beta_lim = 1.0, off bounded to ~0.3) | new + null_escape | random_holdout_boot: qp_dik 0.536, target ≥ 0.79 (DLS 0.794, null_escape 0.807) |
| 8 | **Hygiene**: NaN/inf twist means release and must never poison state; ramp (never clip in one tick) an out-of-range input q; bounded diagnostics; status topic carrying s_lin, s_ang, active bound ids, swing gate and the unwanted ratio (so the UI can say "slowed: J5 limit") | lessons from fwd_dynamics, null_escape, decoupled | Verified one-tick snaps, state poisoning, memory leak |

**Main tunables:**

| Group | Parameters | Notes |
|---|---|---|
| Slow-vs-bend weights | ρ_l = ρ_a = 10; adapt u0 = 0.2, u1 = 0.7, u_pow > 0 | |
| Damping | σ0 = 0.04, λ_max = 0.01 | Keep weak: λ_max = 0.03 drops shoulder progress to 0.65 |
| Acceleration | amax = 20 rad/s² | Set from the motor spec; ~15 is likely safer |
| Braking | a_lim = 8 | |
| Elbow keep-out | elbow_margin = 0.10 rad | ~1.3 mm of reach |
| Feedback / leash | k_fb = 5, leash 0.01 m / 0.04 rad | |
| Swing | v_sw = 1.45, k_sw = 4, w_ref (lost-demand scale), q5 gate 0.12/0.15, hysteresis/dwell | |
| Boot unfold | posture weight and activation threshold | |
| Weighting | L = 0.25 m | Translation vs rotation |

**Effort:** a C++ port with Eigen and eiquadprog is about 3–4 days for the core plus grafts. This is the judges' estimate and has not been measured. Expect under 50 µs per tick, against a Python p99 of 1.4 ms alone and 4–12 ms under parallel load. Plan the port early; a Python 100 Hz node needs a dedicated core.

**Release gates.** Re-run all of the following after *each* graft:
- the visible set, the holdout and sweep77;
- reverse_at_boundary after 2–12 s pushes (push-duration sweep);
- random_holdout_boot;
- slow_fine at 1–10% stick, with a joint-space whip metric;
- chatter_wrist;
- a 10 s J6-stop hold;
- boot yaw;
- a lateral command on the shoulder axis with J5 = 0;
- an unramped zero twist;
- a NaN twist;
- an out-of-range q0.

## Open risks and what the benchmark does not cover

- **The boot corner is unproven.** Every new candidate except null_escape scored 0.26–0.62 on random driving from q=0. Visible boot_zero (0.97–1.00) is misleading because its command sequence happens to unfold the arm first. Graft 7 is a design, not a result.
- **The hardware ceiling is real.** Because of the ±90° wrist, wrist_lost_dir_exact stays at about 0.80–0.82 for every approach, with about 1 s of pure null motion. With any joint pinned (mostly J5 at ±90°) the arm has a 5-D motion subspace, and the commands outside it must be refused or bent. That causes about 90% of residual sweep loss, and graft 2 makes it visible as more stuck time.
- **Joint-space motion is unmeasured.** run.py measures only the tool. Wrist whips of 65–90° at full speed and sub-threshold lurches (ticks with 0 < |cmd| < 0.01 count toward neither progress nor drift) do not appear in any headline number. On the real arm they are a cable, tooling and collision hazard. Add a joint-travel-per-tool-motion metric.
- **The stick is ramped in the bench.** That hides one-tick stops (59–147 rad/s² on an unramped zero) of the kind a real ROS deadzone or command timeout produces.
- **Dynamics:** there is no gravity, torque or payload model. The 20–25 rad/s² acceleration cap binds on most singular and limit ticks (qdd_pk p90 sits at the cap), so the real limit must come from the motors and gearboxes.
- **Motor lag and feedback:** everything is open loop, and the solver's output is assumed to be the true state. Pose leashes, the elbow-side latch in reset() and the acceleration box relative to qd_prev have not been tested with lagged q or a measured-q resync. A resync can place q inside the keep-out band or past a limit, which is exactly where decoupled_wrist, null_escape and nlp_pose froze or snapped. Add a lag-injection test (first-order-lagged q fed back) before hardware.
- **Collisions:** there are no self, chassis or flipper collision checks. Your FCL look-ahead damper should become linear QP rows (nᵀJ_p qd ≥ −ξ(d−d_s)/(d_i−d_s)). With no redundancy these will add dead zones, which should be exposed on the status topic.
- **Tool frame:** the bench tracks the Link6 origin only. A TCP offset changes the Jacobian (a shift; the wrist-centre decoupling is unaffected) and the lever arm at full stretch. Re-run the gates with the real tool.
- **Frames:** base_link is mounted upside down (R_world_base, rpy [π, 0, 0]). Joystick twists must be rotated in the node, and an error there looks like bad kinematics.
- **Timing:** Python p99 reached 7–12 ms under parallel load for several candidates. Budget a C++ node or a watchdog that holds on overrun.
