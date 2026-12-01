# analytic_ik: a resolved-pose servo built on exact closed-form spherical-wrist IK

Solver: `solver.py` (one self-contained file: numpy plus the `math` module). Final parameters are the `make_solver` defaults.
Final runs: `results_solver.json` (run.py --segments) and `sweep_solver.json` (sweep.py --n 150).
The previous interrupted attempt left only `_dls_sweep.txt`, a baseline sweep. Everything here was rebuilt and re-measured.

Dev tools in this directory (none of them touch bench/ or holdout/):
- `test_ik.py` checks IK accuracy against kin.fk.
- `diag.py` / `diagx.py` give a per-tick trace of a scenario or a sweep episode (`sweep:<i>`).
- `probe.py` prints the projection candidates at a given state.
- `qdd_probe.py` finds acceleration spikes.
- `tune.py` evaluates parameter sets in parallel on the visible set plus 60 sweep episodes.
- `timing.py` measures single-process step time.
- `fuzz.py` runs 300 random, boundary and singular starts with extreme twists.
- `extra_scenarios.py` holds self-made validation cases: exact shoulder singularity, boot plus the lost axis, mixed lost axis, near stretch.

## 1. Method

### 1.1 Exact closed-form IK (`SphericalIK`)
These geometry facts were checked numerically against kin.frames(0):
- The J1 axis is base z through (0,0,-0.021).
- The J2 axis passes through p2 = (0,0,-0.106), which is on the J1 axis, so **J1 and J2 intersect**.
- J3 is parallel to J2.
- The 3 deg J2 tilt is a rotation about the J2 axis itself, so it only offsets the q2 zero.
- The 3.7 deg J3 yaw and the 24 mm offset lie in the arm plane.
- z4 == z6 = a and z5 = b, with a.b = 3.7e-6 (pi rounding in the URDF).
- The J4 and J6 axes miss the J5 origin by about 1 um.

Position: wc - p2 = Rot(z1,q1) Rot(z2,q2) u(q3, q4), where u = (p3-p2) + Rot(z3,q3) b(q4) and b(q4) = (p4-p3) + Rot(z4,q4)(wc0-p4).
- **q3** comes from the law of cosines |u|^2 = K + Rr cos(q3 - phi), so q3 = phi -/+ acos(...).
  - phi = 2.97289 is full stretch.
  - The elbow side (q3 below or above phi) is kept from the current q.
- **(q1, q2)** come from Paden-Kahan subproblem 2 on the two intersecting axes. This gives two shoulder branches (q1 and q1 + pi).
  - The branch nearest the current q1 is used.
  - When both branches are about equally near (wrist centre near the J1 axis), both are solved. The one whose wrist stays inside its limits wins.
- Wrist centre in the Link6 frame: w6(q6) = Rot(ax6, -q6) w6(0).

Wrist: Q = R03^T R R0^T = Rot(a,q4) Rot(b,q5) Rot(a,q6), solved exactly with non-orthogonal axes:
- a.(Qa) = (a.b)^2 + cos q5 (1-(a.b)^2), and |sin q5| = |a x Qa|. This gives two branches, +/-q5.
- q4 = SP1(a: R5 a -> Qa) and q6 = SP1(a: Q^T a -> R5^T a).
- At |sin q5| < 1e-7 (exact singularity) only S = q4+q6 is observable. The split is the minimum-norm one, (q4,q6) += (S - q4c - q6c)/2, shifted to respect the +/-90 deg limits.
- The 1 um axis offsets enter through q4 and q6. The solve uses the seed's q4 and q6, then repeats once with the solved values, which converges with a contraction factor of about 1e-6.
- The result: **IK(FK(q)) == q to 1e-12, including at q5 = 0 exactly.** That is what lets the singular-wrist split decide by exact zero rather than by noise.

Projection (target out of reach or limits):
- Reach shell: |wc - p2| is limited to dmax - 4 mm (or the current distance if it is already beyond that). The folded side is limited by the q3 limit.
- J1, J2 and J3 are clamped, and q2 is refit for the clamped q1.
- If no wrist branch is inside the limits, the violating angle is clamped and the other two are refit in closed form (ZYZ chart). The plain-clipped nearest branch is also returned.

**IK accuracy against bench kin.fk** (`test_ik.py`, 5000 random q per row):

| case | pos err (max / p99) | ori err (max / p99) | \|q_ik - q\| |
|---|---|---|---|
| seed = q (self-consistency) | 5.5e-13 / 5.5e-13 m | 2.9e-12 / 2.9e-12 rad | max 8.1e-11 |
| q5 = 0 exactly | 3.6e-13 m | 1.9e-12 rad | max 2.2e-10 |
| \|q5\| in [1e-9, 1e-3] | 1.9e-8 m | 1.0e-7 rad (inside the 1e-7 singular dead zone) | p99 8.7e-8 |
| seed = q + N(0, 0.02) | p99 2.1e-12 m | p99 2.9e-12 rad | one projected outlier (seed on the other elbow side) |

- FastKin (product-of-exponentials FK and Jacobian) matches kin.fk to 1e-15.
- An IK solve takes about 90-120 us in Python.

### 1.2 Servo (`AnalyticServo.step`)
1. **Lead / anti-windup.** The target is stored as a lead l = target (-) current pose, in the weighted metric W = diag(1,1,1,L,L,L) with L = 0.25 m.
   - Each tick: l <- l + c dt - achieved, then it is projected onto the current command direction c^.
   - The along part is clipped to [0, tau |c| + |c| dt], with tau = 0.3 s. The orthogonal part is clipped to `orth_leash` (0).
   - So the target is never more than 0.3 s of stick ahead and never sideways, and it vanishes when the stick is released.
   - It is also reset to the actual pose whenever the executed step was a projection, so it cannot wind up against a limit.
2. **Target(f)** = pose (+) f l (position offset plus exp(rotation vector)). It is solved with the closed-form IK, seeded with the current q.
3. **Line search on f.**
   - f = 1 first. If the joint step fits vmax dt, it is taken: exact tracking with one IK call.
   - Otherwise f_{k+1} = 0.98 f_k / ratio_k, bracketed, for up to 6 IK calls. The result is the largest f that respects the velocity limit.
   - This is the key property: near singularities the arm **slows down along the commanded line** instead of leaving it.
4. **Projected steps** (the IK had to clamp). There are three candidates:
   - the closed-form refit;
   - the plain clip, where the limited joint simply stops;
   - a bounded weighted least-squares step (active-set box LS on W J).

   Each candidate is FK-evaluated and gated by:
   - **Global direction:** cos(m, c) from 0.4 to 0.6 maps to gain 0 to 1.
   - **Per-channel direction:** the cosine is computed separately for the linear and the angular channel (0.5 to 0.7).
   - **Channel-wise Thales test:** an orthogonal projection of the request inside a channel lies on the sphere whose diameter is [0, req_ch]. Motion outside it is *added* motion, for example a rotation that was never asked for. The excess divided by |m|, from 0.15 to 0.45, maps to gain 1 to 0.

   The candidate with the best g (along - 0.5 off) wins. If no candidate is acceptable, the arm does not move.
5. **Reconfiguration.** If the best f still yields less than 30% of the commanded progress, the solver takes the IK of an infinitesimal target (2e-3 weighted). This is where the solution jumps, for example J4 +/-90 deg at J5 = 0. There are two candidate steps:
   - (a) the joint-space chord, scaled to vmax;
   - (b) the "lead joint" (largest normalised jump) moves at full speed, and the other joints get two locked-lead Gauss-Newton steps that **hold the current pose**. This is exact null motion at J5 = 0 or with the wrist centre on the J1 axis.

   A candidate is accepted only if its FK-predicted off-direction motion is at most 0.25 |c| dt.
6. **Shaping.**
   - Braking toward the IK goal: |v| <= sqrt(2 * 25 * |goal|), uniform.
   - Joint-limit braking: discrete-time stopping speed, uniform plus per-joint safety.
   - Uniform acceleration limit at 25 rad/s^2, which is below the 30 rad/s^2 "jerky" threshold.
   - Velocity cap at 1.5 rad/s, then a hard clamp to the URDF limits.

## 2. Singularities and limits

**Wrist (J5 = 0)**
- The IK is exact at q5 = 0. The J4/J6 split is minimum-norm and continuous, and shifted inside +/-90 deg. Feasible paths through the singularity are therefore exact: wrist_cross gives 1.000/0.001.
- When the lost axis a4 x a5 is commanded, the line search gives ~0, so reconfiguration rotates J4 and J6 against each other at 1.5 rad/s as pure null motion.
  - With J5 = 0.03 the chord candidate turns that swing into an "orbit" that already moves along the command.
  - After about 1.05 s, J5 picks up the rotation and the 0.3 s lead is caught up (at most 1.5 rad/s).
- Results: wrist_lost_dir_exact 0.811/0.005 and wrist_lost_dir 0.786/0.122.
  - In wrist_lost_dir, the off comes after J4 reaches its +90 deg limit. As J1 swings, the commanded axis needs J4 slightly beyond 90 deg, so the projection adds about 20% sideways motion.

**Elbow**
- Full stretch is never reached: the reach shell keeps 4 mm (about 0.1 rad of q3) away, so the Jacobian stays well conditioned and the inward command always works (elbow_stretch segment 2: 0.997/0.004).
- The elbow branch, q3 below or above phi, is kept; the elbow never flips.
- The folded side is bounded by the q3 = 0 limit, which is about 0.17 rad from the true fold.
- In elbow_stretch the outward push is actually stopped by **J5 reaching -90 deg** while the orientation is held, not by the stretch itself.
  - The solver stops there: segment 0 is 0.558/0.002.
  - Sliding in +z then rotates the tool, which is added motion, so it is gated to partial speed: 0.581/0.177.

**Shoulder**
- J1 is chosen mod pi nearest the current value. Near the axis both J1 branches are tried, and the one whose wrist can compensate is preferred.
- The f line search turns the v/r J1 demand into a Cartesian-consistent slowdown: shoulder_pass gives 0.897/0.002 with J1 saturated at 1.5 rad/s.
- With the wrist centre exactly on the axis and a sideways command, the reconfiguration holds the pose while J1 rotates. The self-made test `shoulder_exact_w` gives 0.78 progress.
- A J1 flip by pi is never executed: it would sweep the arm, and the off gate rejects it.

**Joint limits**
- lim_viol is 0 everywhere, including the sweep and fuzzing.
- Limit braking makes joints arrive at a limit with about zero speed, so qdd_pk stays at 25 and jerky is 0.
- Pushing into a limit produces a projected step that is gated:
  - roll into J6 at its limit: the plain clip gives no motion; a J1/J4 "substitute" roll within about 45 deg passes the 0.5/0.7 angular gate at partial speed;
  - roll + z with J6 at its limit: z translation continues (joint_limit_roll segment 1 is 0.715/0.414; the 0.41 is mostly the dropped roll, which counts as off).

**Velocity limits**
- Velocity is enforced by the f line search (direction-preserving), uniform scaling, and the final cap. vel_viol is 0 everywhere; qd_pk is 1.500.

**Boot pose q = 0**
- IK(FK(0)) == 0 exactly, so start-up has no jump. boot_zero gives 1.000/0.001.
- A rotation about the lost axis from q = 0 (self-made `boot_lost`) only reaches 0.11. The wrist centre would have to move while J2 = 0 and J3 = 0 both sit on their limits.

## 3. Tunables (make_solver defaults)

| param | default | meaning |
|---|---|---|
| tau | 0.3 s | lead (catch-up) horizon; 0.15 to 0.8 changes little (tested) |
| orth_leash | 0 | orthogonal error the target may keep; 0 means no sideways corrections, which count as "off" |
| amax / abrake / alim | 25 / 25 / 20 rad/s^2 | acceleration limit / braking toward the goal / braking at joint limits |
| cos_zero, cos_full | 0.4, 0.6 | global direction gate for projected steps |
| lin_cos0/1, ang_cos0/1 | 0.5/0.7, 0.5/0.7 | per-channel direction gates |
| ex_full, ex_zero | 0.15, 0.45 | Thales "added motion" gate |
| off_w | 0.5 | candidate score = along - off_w * off |
| starve, reconf_eps, reconf_off | 0.3, 2e-3, 0.25 | when to reconfigure, the probe target size, and the allowed off motion |
| reach_margin | 4 mm | stretch keep-out |

The gates set the trade-off between progress and off, and the trade-off is smooth. On the visible set plus 60 sweep episodes:
- strict (ang 0.85/0.95): VIS 0.842/0.035, sweep 0.703/0.051;
- **chosen**: VIS 0.864/0.045, sweep 0.737/0.072;
- lenient: VIS 0.873/0.050, sweep 0.757/0.084;
- gates disabled: VIS 0.866/0.047 off, sweep 0.737/0.084, with joint_limit_roll off 0.15.

## 4. Final numbers

| | progress | off | stuck | other |
|---|---|---|---|---|
| visible (mean of 11) | 0.864 | 0.045 | 0.078 | lim/vel/jerky/NaN all 0, qdd_pk 25, drift max 0.001 |
| sweep (150) | 0.700 (p10 0.392) | 0.082 (p90 0.183, max 0.390) | 0.148 | 0 NaN/lim/vel/jerky; qdd_pk p90 25; drift max 0.0028; ms_p99_max 5.1 (loaded host) |
| dls_baseline sweep, for reference | 0.751 | 0.321 | 0.039 | 53 jerky |

The sweep shows the policy trade-off plainly. Progress is about 0.05 below DLS because the solver refuses to move when the only available motion is mostly unwanted (stuck 0.148). In exchange it produces about 4x less off motion, no jerks, and no limit or velocity violations. Looser gates (cos 0.3/0.5, ang 0.5/0.7, ex 0.2/0.6) give roughly +0.02 progress and +0.012 off on the 60-episode subset.

Timing, single process on a heavily loaded 16-core host (load ~45): median 0.72 ms, p99 1.84 ms, max 3.4 ms per step. `run.py`'s ms_p99 is at most ~2.2 ms.

## 5. Known weaknesses (honest)

- **Stuck at joint limits is real, but it is policy.**
  - The arm has 6 DOF, so with one joint at a limit only a 5-D motion subspace is left. Any command outside it can either be executed with off motion or be refused. The gates refuse mostly-unwanted motion.
  - So stuck in the sweep is higher than DLS (DLS moves anyway with off 0.32). The wrist joints at +/-90 deg, especially J5 = -90 deg with an orientation hold, are the main trap: random_joystick segments 11-14.
- **Lost-axis rotations cost about 1.05 s of null-motion J4/J6 swing** (1.57 rad at 1.5 rad/s). This is a hard bound for any solver that respects 1.5 rad/s and avoids off motion. The 0.3 s lead recovers part of it.
  - The catch-up runs at up to 1.5 rad/s (3x the stick) right after the swing. That is resolved-pose behaviour, and the operator will notice it.
- **wrist_lost_dir off 0.12:** after J4 reaches +90 deg, the commanded world axis drifts beyond the J4 limit as J1 moves. The swing direction is chosen locally (nearest branch); there is no look-ahead.
- **Boot pose plus a lost-axis rotation** (self-made test) is nearly blocked, because J2 = 0 and J3 = 0 sit at their limits at boot.
- **Drift:** up to about 0.003 m-equivalent after release in the sweep. This is acceleration-limited deceleration of joints that were moving fast near singular configurations, about 4 ticks.
- **The reach margin (4 mm)** gives up a little workspace near full stretch.
- **The gating and candidate machinery is heuristic** (cos / Thales thresholds). A QP-based projection would be cleaner; see below.
- **pos_err/ori_err versus the integrated stick** grow in infeasible scenarios by design: no sideways corrections are made (orth_leash = 0).

## 6. Production / C++ / ROS 2 notes

- **Dependencies:** none beyond Eigen in C++. The IK is closed form; the only linear algebra is a 6x6 solve (box LS and the reconfiguration Gauss-Newton step).
  - A production version could replace the three projection candidates and the gates with one small QP (OSQP or qpOASES): maximise along subject to |off| <= k along and the joint box. Pinocchio is not needed, since the FK/Jacobian here is about 60 lines of product of exponentials.
- **C++ port:** about 700-900 LOC (IK ~250, FK/Jacobian ~80, servo ~300, tests ~200), roughly 3-5 days including tests against this Python version. The tests should cover IK(FK(q)) == q, the singular split and the bench traces.
  - Expected cost is about 20-50 us per tick. Each tick makes at most ~10 IK calls plus ~6 FK calls, all on 3x3 matrices.
- **ROS 2 integration:**
  - A 100 Hz wall timer in a `rclcpp` node subscribes to the twist (`geometry_msgs/TwistStamped` in base_link; convert world-frame sticks with R_world_base) and publishes `sensor_msgs/JointState` on /joint_states.
  - Reuse arm_teleop's parameter YAML and joint names.
  - Keep the solver state (q command, qd, target lead) in the node.
  - On command timeout, send zero twist; the lead collapses and the arm stops in a few ticks.
  - Seed q from the firmware boot pose (q = 0 works exactly) or from measured joint states once they exist.
- **When measured feedback exists:** re-seed q only when the error exceeds a threshold, to avoid fighting the integrator. The IK is seed-continuous, so re-seeding is safe.
- **Safety extras to add:** self-collision (reuse arm_teleop/self_collision.py as an extra veto on the chosen step), a URDF-axis self-check at start-up (spherical-wrist residual and the J1/J2 intersection, falling back to DLS if it fails), and a watchdog.
