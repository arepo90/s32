# qp_dik: constrained-QP differential-IK joystick servo (dicerox 6R)

Files (all in this dir):
- `solver.py`: the deliverable. Self-contained: numpy + `scipy.linalg.lapack` only. Exposes `make_solver(kin, dt, **params)`.
  Final params are baked in as defaults.
- `results_solver.json`, `sweep_solver.json`: final `run.py --segments` and `sweep.py --n 150` outputs.
- `final_run.txt`, `final_sweep.txt`: the same runs as text.
- Diagnostics: `diag.py` (per-tick trace with solver internals, also takes `sweep:<i>`), `tune.py` (parallel parameter
  sets on visible + mini-sweep), `sweep_worst.py`, `cmp_eps.py`, `diag_lock.py` (feasibility angle with a locked joint),
  `stress.py` (corner starts, 5x stick, step commands), `prof.py`, `qp.py`/`test_qp.py` (QP solver checked against SLSQP).
- `archive/`: v0 from the interrupted attempt, plus the chronological progress log.

## 1. Method

On every 10 ms tick, solve one strictly convex QP over x = [qdot (6), s_lin, s_ang]:

    min  || W (J qdot - S v - k_fb e) ||^2                                    task error
       + rho_l |W v_lin|^2 (1 - s_lin)^2 + rho_a |W v_ang|^2 (1 - s_ang)^2      cost of slowing down
       + qdot^T (D_sdls + mu I) qdot                                          weak selective damping
       + mu_sw * gate * (n0 . qdot - r_sw)^2                                  wrist-reconfiguration bias
    s.t. lb <= qdot <= ub     (velocity box ∩ position dampers ∩ elbow keep-out ∩ acceleration box)
         0 <= s_lin, s_ang <= 1

- J is the geometric Jacobian at the Link6 origin in base_link, computed by an own FK. All axes are ±z, so each
  joint is a planar column mix: 64 us vs ~600 us for the bench's Rodrigues version, and it matches kin.py to 3e-16.
- W = diag(1,1,1,L,L,L) with L = 0.25 m, which is the benchmark metric. S = diag(s_lin I3, s_ang I3).
- **The slack scales make the QP direction-preserving.** For a fixed feasible set, minimising over s gives
  `|off|^2 + rho/(1+rho) * |shortfall along the command|^2`. When the box cannot deliver the command, the QP
  shortens it instead of bending it, and the trade-off is set explicitly by rho. Translation and rotation have
  separate scales, so a blocked group can be dropped while the other continues (joint_limit_roll segment 1:
  "lift continues while roll is blocked").
- **Unwanted-motion adaptation (two-pass).** The quadratic form above still moves when the only feasible motion is
  mostly sideways (theta > 45 deg). After the first solve I compute the predicted unwanted-motion ratio
  u = |predicted motion in directions the stick did not ask for| / |progress along what it asked for|. Each
  commanded group is projected separately, so dropping a whole group does not count. If u > u0, the QP is
  re-solved with rho scaled down by a smoothstep from 1 at u0 to rho_lo at u1. The ratio is set by geometry
  (tan theta) and not by the scale chosen, so this rule has no feedback loop. Only about 10% of ticks need
  the second solve.
- **CLIK reference.** p_ref/R_ref advance by the *predicted* twist J qdot (beta_ref = 1), not by S v. The feedback
  k_fb e (5 /s, leashed to 1 cm / 0.04 rad) therefore only removes Euler-integration and linearisation drift.
  With beta_ref = 0, the CLIK term keeps asking for the pose the QP deliberately gave up (for example orientation
  at a J5 limit), and the QP answers by slowing down. That gave 7x more "stuck" (visible 0.068 -> 0.011).
- **Release.** On a zero twist the reference snaps to the current pose and the QP is solved with v = 0. qdot then
  decays inside the acceleration box, mostly through null motion. Measured drift is 1e-4 m-equivalent or less,
  and there is no pose-holding settle.
- **QP solver.** An in-file Goldfarb-Idnani dual active-set method (exact, finite). The ~8 variables and 16 box rows
  return in 0-5 active-set iterations, and there were 0 failures in 18.8k solves across the visible set. H^-1
  comes from LAPACK potrf/potri. Important: `np.linalg.inv` or `solve(A, I)` take a multi-RHS OpenBLAS path whose
  thread hand-off cost 6 ms p99 on the loaded benchmark machine. A NaN/failed solve falls back to a clipped
  solution, so the output is always finite and inside the box.

## 2. Limits and singularities

**Joint position limits.** Each joint gets a discrete-time "braking" damper:
|qdot toward the limit| <= v such that braking at a_lim = 8 rad/s^2 stops exactly at the limit (sqrt profile,
Faverjon-Tournassoud style with zero safety distance). A hard guard (limit - q)/dt follows. Motion *away* from a
limit is never restricted. lim_viol = 0 on every visible scenario, on all 150 sweep episodes, and in the stress
test (starts exactly at the limits, 5x stick).

**Velocity limits.** A hard box of 0.995 x 1.5 rad/s, giving vel_viol = 0. Because the box is hard, weak damping
is enough. With lam_max = 0.01 versus the 0.05 that DLS/SDLS need to stay bounded, saturated directions
*slow down along the command* (s < 1) rather than being bent by damping.

**Acceleration.** A box of 20 rad/s^2 around the previous command (jerky threshold 30). Position bounds take
priority if the two conflict. qdd_pk <= 20 everywhere.

**Wrist (J5 = 0).**
- *Feasible paths through it* (wrist_cross): the command lies in the column space, damping is weak, and nothing
  acts as a wall, so the arm passes at full speed. Progress is 0.999, off 0.000.
- *Lost direction* (rotation about a4 x a5): an exact solve is impossible. Two mechanisms work together:
  - At |q5| > 0, J4/J6 counter-rotation has the first-order effect q5 * qdot4 about n. Because damping is weak and
    the box is hard, the QP already counter-rotates at the velocity cap in the correct sense. That *is* the escape
    motion: as J4 turns, a5 swings toward n and J5 picks up authority.
  - At exactly q5 = 0 there is no first-order effect and the choice is a symmetric tie, so a gated **swing bias**
    is added. The wrist demand ω_w is computed decoupled: the arm takes the wrist-centre velocity, and the wrist
    supplies whatever angular velocity the arm does not. The bias then picks the J4 offset d = atan2(ω_w·n, ω_w·a5)
    or d ± π that aligns a5 with the in-plane demand. Each candidate is clipped to the J4/J6 limits (J6 moves by
    -d) and scored on alignment, J5 room and hysteresis. It enters the QP as a soft cost on the null direction
    n0 = (e4 - e6)/√2, with rate k_sw d capped at 1.45 rad/s.
  - The gate opens only when |q5| < ~0.27 rad AND the direct J4/J6 rate would exceed 1x the cap
    (need = |ω_n| / (|sin q5| * 1 rad/s)). It never fires on a well-conditioned wrist.
  - An earlier version solved the arm and wrist jointly. That let a singular *shoulder* push translation onto
    wrist rotation and swing the wrist for no reason (shoulder_pass 0.05 -> 0.77 after the fix).
  - Result: wrist_lost_dir_exact goes 0.24 -> 0.82 progress (swing off vs on). wrist_lost_dir is 0.84.
  - The ~1 s reconfiguration (90 deg of J4 and J6 at 1.5 rad/s) is null motion. It counts as "stuck" time
    (stuck 0.09 on _exact) but does not move the tool.
- *NEO sigma_min damper* (Haviland & Corke): implemented (`neo=True`, finite-difference d sigma_min/dq) and
  measured. It **turns the wrist singularity into a wall**: wrist_cross drops 0.999 -> 0.30 progress with stuck
  0.67. It also forces escape motion at boot: boot_zero drops 0.98 -> 0.75 with off 0.27. It is off by default.
  For this arm, blocking motion into a singularity is the wrong policy at the wrist, because the singular set is
  crossed on perfectly feasible paths.

**Elbow.**
- *Stretched* (q3 = 2.9727): this is the only singularity treated as a wall. A one-sided keep-out band with
  margin 0.10 rad on the side q0 starts on, using the same braking damper (a_elb = 3 rad/s^2). That costs about
  1.3 mm of reach (two-link geometry). The arm never reaches sigma ≈ 0, so the inward command always works:
  elbow_stretch segment 2 reaches 0.95 or better, and nothing sticks at the boundary. Pushing further outward
  slows smoothly to a stop. Sliding along the boundary is allowed.
- In the elbow_stretch scenario the binding constraint is actually **the J5 = -90 deg limit**, reached at
  q3 ≈ 2.6 before the elbow band. Holding orientation while reaching out needs J5 beyond -90 deg.
- *Folded* (q3 → 0): this coincides with the J3 lower limit and is handled by its position damper.
  sigma_min there is still 0.034.

**Shoulder** (wrist centre on the J1 axis): no special term. The sideways command needs about 5 rad/s on J1. The
hard box caps J1, the slack scales the whole command down (direction kept), and as the wrist centre leaves the
axis the reachable speed grows quickly. shoulder_pass reaches about 0.88 progress with off 0.09. The off comes
mostly from the first 0.1 s, while J1 is still accelerating inside the acceleration box.

**Boot pose q = 0** (wrist exactly singular, J2 and J3 both at their limits): starts cleanly with no NaN and no
jump. boot_zero progress is 0.985, off 0.013.

## 3. Tunables (defaults = final)

| param | value | meaning |
|---|---|---|
| rho_l / rho_a | 10 / 10 | slow-down cost x \|Wv\|^2. Main progress-vs-off knob (see the table below) |
| adapt, u0, u1, rho_lo, u_pow | on, 0.2, 0.7, 0.05, 0 | unwanted-motion ratio adaptation (second solve). u_pow>0 keeps shrinking rho beyond u1: u_pow=2 -> sweep150 off .147->.138, progress .791->.784 but stuck .029->.061, so left at 0 ("never freeze" ranks first) |
| w_lin / w_ang | 1 / 1 | task priority weights. 0.5 or 2 on rotation made off worse (sweep off 0.178 / 0.162 vs 0.135) |
| sigma0 / lam_max / mu | 0.04 / 0.01 / 1e-5 | weak SDLS damping. lam_max 0.03 cut shoulder progress 0.88 -> 0.65 |
| vmax_frac, amax, a_lim | 0.995, 20, 8 | velocity box, acceleration box, limit braking decel |
| elbow_q3, elbow_margin, a_elb | 2.9727, 0.10, 3 | stretched-elbow keep-out (margin 0.03-0.1 made no measurable difference) |
| k_fb, leash_p, leash_r, beta_ref | 5, 0.01, 0.04, 1 | CLIK |
| swing, mu_sw, k_sw, v_sw, need0, need_w, q5_on, q5_w, sw_margin, sw_demand | on, 0.02, 4, 1.45, 1, 1, 0.12, 0.15, 0.04, 0.03 | wrist reconfiguration bias |
| neo, neo_si, neo_ss, neo_xi | off | NEO sigma_min damper (experiment only) |

Trade-off measured with adapt off (visible mean / sweep-40 mean):

| rho | progress | off |
|---|---|---|
| 0.1 | .817 / .706 | .043 / .082 |
| 0.3 | .857 / .761 | .058 / .104 |
| 1 | .887 / .811 | .078 / .133 |
| 3 | .902 / .836 | .091 / .152 |

The final setting (rho = 10 plus adaptation) gives about 0.895 visible / 0.825 sweep-60 progress at off
0.077 / 0.135 and stuck 0.008 / 0.024. That is a small shift of the frontier rather than a free lunch. If the
operator prefers less sideways motion, use rho ≈ 0.3 to 1 (more slowing, more "stuck" ticks).

## 4. Known weaknesses (honest)

- **Myopic.** The QP is a one-tick local method. Anything that needs *planning* (the lost wrist direction) is a
  heuristic bias bolted on: the swing gate and its target. That is the least principled part of the design and
  has about 12 parameters.
- **The reconfiguration costs about 1 s of no tool motion** at an exact wrist singularity: J4 and J6 must each
  turn about 90 deg at 1.5 rad/s. This is a hardware limit (±90 deg wrist, no 180 deg flip), but the null motion
  is visible to the operator. In wrist_lost_dir the needed J4 swing is exactly at the J4 limit, so the final
  alignment is partial, and progress there is bought with off ≈ 0.13.
- **Joint limits dominate the residual "off".** J5's ±90 deg range is the most common blocker in random driving.
  With J5 locked, many translations are 13-40 deg outside the reachable 5-D subspace. Every local method can only
  choose between slowing and drifting there. The adaptation biases toward slowing when the drift would be large.
- **Weighting is metric-specific.** W uses L = 0.25 m like the judge's metric. A different operator notion of
  "how bad is 1 rad/s versus 1 m/s" should change L.
- **No self-collision term.** The prior-art FCL gate could be added as extra linear rows
  (n^T J_p qdot >= -xi (d - ds)/(di - ds)). The QP already takes general rows, which is how the NEO experiment
  was done.
- **Open loop.** The solver integrates its own command. If the firmware lags, the reference does not know.
  With feedback, feed measured q to `step` and keep `qd_prev` from the command stream.

- **Sweep notes.** The sweep's `progress_min = 0.0` is episode 89, whose random stick input is all zeros (no
  commanded motion, so progress is 0/0 and reported as 0). It is not a freeze. The real worst cases start on the
  *far* elbow branch (q3 > 2.97, about 15% of uniform starts) or near J5 = ±90 deg. Episode 144 starts at
  q3 = 3.145, and the commanded outward motion is blocked by the far-side elbow band. The arm then slows to
  about 0.07 progress with 0.15-0.3 sideways motion instead of stopping cleanly. That is the residual
  rho_lo setting at work.

## 5. Production / C++ / ROS 2 notes

- **Compute.** About 0.3-0.5 ms median and 1-2 ms p99 per tick in Python on the loaded benchmark machine. Cost is
  FK 64 us + one 6x6 SVD + a decoupled 3x3 solve + 1-2 QP solves. In C++ with Eigen (fixed-size 6x6 / 8x8),
  expect well under 50 us.
- **C++ port.** About 400-500 LOC:
  - FK/Jacobian: ~60
  - Goldfarb-Idnani QP: ~150, or use `eiquadprog` (header-only, same algorithm), qpOASES, or OSQP
  - bounds/swing/adaptation: ~200
  - about 2-3 days including a replay test against these Python traces. Fixed-size Eigen types, so no heap
    allocation in the loop.
  - Pinocchio could supply FK/J from the URDF, but the hand-rolled ±z version is simpler and faster.
- **ROS 2.**
  - Package: a `rclcpp` component node at 100 Hz on a wall timer.
    - Input: `geometry_msgs/TwistStamped` (convert world/tool frame into base_link with R_world_base, and apply
      the joystick deadzone so "released" is an exact zero).
    - Output: `sensor_msgs/JointState` on /joint_states.
  - Parameters map 1:1 to the constructor kwargs, with dynamic reconfigure for rho, amax, and the swing toggle.
  - Publish diagnostics (s_lin, s_ang, sigma_min, swing gate, active constraints, unwanted ratio) on a debug topic
    so the operator UI can show "slowed: joint limit J5" and similar.
  - A command watchdog should treat a stale twist (>100 ms) as release.
  - Seed with the firmware boot pose q = 0. The solver starts there cleanly.
- Libraries a production version could use: OSQP or qpOASES with warm start (not needed at this size), Pinocchio
  for kinematics plus the collision rows (hpp-fcl), `eiquadprog` as a drop-in for the dual active-set solver.

## 6. Final measured results (solver.py, defaults)

Visible set (`results_solver.json`):
- nominal_translate, nominal_rotate and wrist_cross: 1.000 progress, off ≤ 0.001.
- wrist_lost_dir: 0.843 / 0.136.
- wrist_lost_dir_exact: 0.822 / 0.053 (stuck 0.09, the null-motion reconfiguration).
- boot_zero: 0.985 / 0.013.
- elbow_stretch: 0.788 / 0.100. Inward segment 0.972.
- shoulder_pass: 0.884 / 0.094.
- joint_limit_roll: 0.851 / 0.148.
- random_joystick: 0.819 / 0.153.
- random_joystick_fast: 0.859 / 0.151.

Across every visible scenario: lim_viol 0, vel_viol 0, jerky 0, no NaN, qdd_pk ≤ 20, drift ≤ 1e-4.
p99 is 1.1-1.8 ms on the loaded machine, with one 4.2 ms load spike.

Reference: dls_baseline on the same set gives:

| scenario | dls_baseline (progress / off) |
|---|---|
| wrist_cross | 0.906 / 0.055 |
| wrist_lost_dir_exact | 0.398 / 0.614 |
| shoulder_pass | 0.644 / 0.356 |
| random_joystick | 0.768 / 0.325 |

Sweep n = 150 (`sweep_solver.json`):
- progress mean 0.791, p10 0.512. min 0.0 is the all-zero-command episode 89.
- off mean 0.147, p90 0.273.
- stuck 0.029.
- 0 NaN, 0 limit or velocity violations, jerky 0, drift ≤ 1.5e-4, ms_p99_max 4.3 (under parallel machine load).
