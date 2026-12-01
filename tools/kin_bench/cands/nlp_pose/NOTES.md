# nlp_pose — per-tick trust-region nonlinear IK toward a leashed target pose

Solver: `cands/nlp_pose/solver.py` (single file, numpy only; scipy not needed at run time).
Final official outputs: `results_solver.json`, `sweep_solver.json` (tables reproduced at the end).

The previous attempt left this directory empty, so everything here was written and measured fresh.

## 1. Method

State: the target pose `T_ref`, the last output `q_out`, and the last joint velocity `qd`.
Each 10 ms tick, given `q` (our own last command) and the stick twist `c` (base_link):

1. **Target integration.** `p_ref += v dt`, `R_ref = exp(w dt) R_ref`.
2. **Directional anti-windup leash.** The weighted error is `e = W pose_error(T_ref, fk(q))`,
   with `W = diag(1,1,1,L,L,L)` and `L = 0.25 m`, the same weighting the benchmark uses.
   It is split along `ĉ = Wc/|Wc|`:
   * The lead along the command, `a = e·ĉ`, is clamped to `[0, lead_ticks·|Wc|·dt]`. It can
     never be negative, so reversing the stick never fights accumulated windup. This is why
     the inward command after full stretch works immediately.
   * The orthogonal error is clamped to `perp_max = 1 mm`, and only `perp_rate = 0.2 mm` per tick
     of it is corrected.
   * `T_ref` is then re-anchored as `fk(q) ⊕ (a ĉ + e_perp)`. When the stick is released
     (`|c| = 0`), it is re-anchored exactly on `fk(q)`, so there is no pose-holding settle and
     drift is zero up to braking.
   * The goal increment for this tick is `g = min(a, (1+catchup)|Wc|dt)·ĉ`, so after a slow-down
     the arm catches up at no more than 1.5× the commanded speed.
3. **Bounded nonlinear least squares** (Gauss-Newton/LM with an exact box-QP per step):

   ```
   min_{q, s}  (K/n)^2 ||W(δ(q) − diag(g) s − perp)||^2     δ(q) = W[p(q)−p0 ; log(R(q)R0ᵀ)]  (exact)
             + γ^2 Σ_i (|g_i|/n)^2 (1 − s_i)^2              missing commanded motion
             + γ_t^2 ||tie(s)||^2                             prefer a uniform slow-down over dropping axes
             + μ^2 ||q − q_prev||^2                           minimal motion / LM damping
             + Σ_i w_i^2 (v_iᵀ(q − q_att))^2                  near-null-space reconfiguration (step 5)
   s.t. q ∈ [lo, hi],  s_i ∈ [0, 1] for each commanded twist component
   ```

   The quantities are:
   * `n = |g|`, which normalises the problem so that the weights are scale free.
   * `s_i`, the per-axis speed fractions. A commanded axis may be slowed or dropped but never
     reversed. Motion on an uncommanded axis is "off" and is priced by `K`.
   * The box `[lo, hi]`, which is the trust region. It is the intersection of:
     - the joint limits;
     - `q_prev ± 0.985·vmax·dt`;
     - the accel box `q_prev + qd·dt ± a_max·dt²` (lowest priority: it is clipped into the hard box);
     - a braking curve `|v| ≤ sqrt(2·a_brake·dist)` toward every limit;
     - an elbow keep-out band `|q3 − q3s| ≥ 0.15 rad` (q3s = 2.97289, stretch, independent of q1 and q2).
       If the arm starts inside the band, q3 may only move away from stretch.

   Each Gauss-Newton step solves the bounded linear LS exactly with `box_lsq`. This is a primal
   active-set method on the normal equations. `boxqp_test.py` checks it against scipy `lsq_linear`
   (BVLS) on 3000 random problems: worst relative objective excess 2.6e-6. The QP has 6 + m
   variables, where m is the number of nonzero twist components, so 7 to 12. The loop stops when
   the exact FK increment matches the linear prediction to `conv_tol·n`. `n_iter = 2`.
4. **Adaptive K (position-block probe).** A one-shot linear probe solves the same problem
   strictly (`K_hi`) with joint *speed* unlimited and only position limits (within `probe_T` of
   travel). `f_pos` is the commanded fraction it achieves, and `K = K_lo + (K_hi − K_lo)·f_pos`.
   * Pure velocity saturation (for example the shoulder pass) stays strict: the arm slows down
     and keeps its direction (off 0.002).
   * A real position block (a joint at its limit, the elbow band) relaxes `K`, so the arm keeps
     moving with bounded off-axis motion instead of freezing.

   A direction cone shrinks the task part of a step whose off/along ratio still exceeds
   `beta_lo .. beta_hi`. It shrinks only the task part. The near-null-space part is kept,
   because it barely moves the end effector and is what unlocks lost directions. Without
   that, exact-singular escapes deadlock.
5. **Lookahead reconfiguration.** This runs only when some singular value of `W J` is below
   `sigma0 = 0.04`.
   * The current pose is advanced along the command by `lookahead = 0.25 s` and solved with an
     analytic Pieper IK:
     - q3 is seeded from a distance table (wrist centre to the J2 axis versus q3) on the current
       elbow branch;
     - 4 damped-Newton steps follow on J1–J3 for the wrist centre;
     - the wrist uses a closed-form ZYZ (two branches), choosing the in-limit branch nearest to q.
   * `q_att` is that solution clipped to one tick of travel. It is attracted **only along the
     right-singular vectors with σ < σ0**, with weight `w_att·(1 − σ/σ0)`.

   At a straight wrist that subspace is J4/J6 counter-rotation, so J4 swings toward the angle at
   which the commanded axis becomes the J5 axis. At full stretch it is the J2/J3 null motion, so
   the elbow bends. In well-conditioned configurations the term is exactly zero.

### How this differs from plain differential IK (and what the nonlinearity actually buys)

Differences that matter, all measured:
* **The residual is the exact FK pose increment**, not `J·qdot·dt`. Tracking is exact to
  numerical precision: nominal and wrist_cross give progress 1.000, off 0.000, and pos_err and
  ori_err ≈ 0. The target pose removes the orientation drift that first-order DLS shows (DLS
  baseline ori_err 0.09 on wrist_cross).
* **Hard trust-region box**, covering limits, speed, acceleration and braking, with
  **per-axis scale variables inside the optimisation.** Saturation becomes a direction-preserving
  slow-down instead of a clipped and distorted velocity. lim_viol and vel_viol are 0 everywhere,
  jerky is 0, and qdd_pk is ≤ 25 rad/s².
* **Leash and windup policy.** Lead is only along the current command and never negative.

**Honest answer to "does the per-tick NLP find second-order moves?": No.**

Ablations, run with `ablation_scenarios.py` (exact-singular starts) and the visible set plus the 150-episode sweep, all with the final defaults:

| variant | wrist_lost_dir_exact | stretch_exact_in (q3 = q3s, radial inward) | sweep / visible set |
|---|---|---|---|
| default | 0.81 / 0.04 | 0.97 / 0.04 | sweep 0.761 / 0.123 |
| `w_att=0` (NLP alone, no lookahead IK) | **0.00 / 0.00 (frozen)** | **0.00 / 0.00 (frozen)** | sweep 0.760 / 0.123; every other visible scenario identical |
| `n_iter=1` (single Gauss-Newton step = exact-residual differential IK) | 0.81 / 0.04 | 0.97 / 0.04 | **within 0.01 everywhere** (sweep 0.761 / 0.124), about 25 % faster |

At an exact singularity the lost direction has an exactly zero gradient for every joint (the
symmetric tie), so no local Newton or LM iteration leaves it.

With a ±vmax·dt = ±0.015 rad trust region, the second-order effect available inside one tick
is about 0.015² ≈ 2e-4 rad, against a commanded 5e-3 rad. Re-linearising from the true FK every
tick already removes the remaining linearisation error, so extra iterations change nothing
measurable at 100 Hz.

The J4 swing and the elbow bend come from step 5: a finite-horizon (0.25 s) global/analytic
look, injected only into the null space. The NLP framing pays for itself through the exact
residual, the box and the scale variables, not through iterations. The iterations stay
available (`n_iter`) and are residual-gated, which matters at lower loop rates.

## 2. Singularities, limits

* **Wrist (J5 = 0).** Two cases:
  - Feasible crossing (wrist_cross): the command is along a5, which stays in the range of J at
    J5 = 0, so the exact-residual QP keeps full speed (1.000 / 0.000, qd_pk 0.80).
  - Lost axis a4×a5: at J5 = 0.03 the QP itself drives J4 at 1.48 rad/s, slow at first because
    tilt is only 0.03·tan(ΔJ4). At exactly J5 = 0 the null-space attraction swings J4 toward the
    lookahead-IK angle. The branch is chosen deterministically: for wrist_lost_dir_exact
    J4 = 0.8 − π/2 is the only in-limit choice, and an exact tie keeps the seed's J4. J6
    counter-rotates. Progress about 0.81 in both lost-direction cases. Joint speed ≤ 1.48 rad/s,
    acceleration ≤ 25 rad/s².
* **Elbow.** Stretch is kept 0.15 rad away by the keep-out band. That loses only about 2 mm of
  reach (r = sqrt(a²+b²+2ab cos θ)) but keeps radial inward authority. The leash never stores
  outward windup, so reversing works at once: elbow_stretch segment 2 gives 0.996 / 0.009. From
  an *exactly* stretched start (only possible when the arm boots there), the table-seeded IK and
  null-space attraction bend the elbow (stretch_exact_in 0.97 / 0.04; frozen at 0.00 without it). On the folded side q3 ≥ 0 is a
  hard joint limit.
* **Shoulder (wrist centre on the J1 axis).** This is a velocity-saturation problem. The probe
  says no position block, so `K → K_hi`, and the arm slows down along the exact direction:
  shoulder_pass 0.753 / 0.002, J1 at 1.48 rad/s. There is no special handling of the exact
  shoulder singularity beyond what the null-space attraction gives.
* **Joint limits.** These are hard bounds in the box, plus a braking curve
  (`a_brake = 12 rad/s²`), so joints arrive at a limit with zero speed. lim_viol is 0 in all
  runs. When a limit blocks the command, the per-axis scales drop the blocked component (for
  example joint_limit_roll segment 1: z translation keeps going while the roll is dropped).
  If nothing exact remains, relaxed `K` allows bounded off-axis motion. This is a policy choice;
  see the weaknesses.
* **Velocity.** The box is `±0.985·vmax·dt`, plus the acceleration box. vel_viol is 0 everywhere
  and qd_pk is 1.478.
* **Boot pose q = 0.** This is exactly wrist-singular, with J2 at its upper limit (0) and J3 at
  its lower limit (0). It starts cleanly: there is no NaN, the QP is always positive definite
  because of the μ and γ rows, and boot_zero gives 0.987 / 0.001.

## 3. Tunables (defaults baked into `make_solver`)

| param | default | meaning |
|---|---|---|
| `K` / `K_hi` | 1.0 / 5.0 | off-axis penalty when position-blocked / when only speed-limited |
| `gamma`, `gamma_tie` | 1.0, 2.0 | value of commanded progress; preference for uniform slow-down over dropping axes |
| `mu` | 0.02 | minimal-motion damping |
| `lead_ticks`, `catchup` | 8, 0.5 | leash length along the command; max catch-up speed factor |
| `perp_max`, `perp_rate` | 1e-3, 2e-4 | off-axis error budget / per-tick correction |
| `a_max`, `a_brake`, `vel_margin` | 25, 12, 0.985 | accel box (rad/s²), braking curve, speed margin |
| `elbow_margin` | 0.15 rad | stretch keep-out band |
| `sigma0`, `w_att`, `lookahead` | 0.04, 2.0, 0.25 s | reconfiguration attraction (insensitive: 0.06/4 and 0.5 s give the same numbers) |
| `beta_lo`, `beta_hi`, `off_free` | 0.5, 1.5, 0.05 | direction cone |
| `probe_T` | 0.03 s | position-block probe horizon |
| `n_iter`, `conv_tol` | 2, 2e-3 | Gauss-Newton iterations (residual-gated) |

**Pareto of the policy knobs** (150-episode sweep, progress / off / stuck; DLS baseline
0.751 / 0.321 / 0.039):

| setting | progress | off | stuck |
|---|---|---|---|
| tie 1, K 1 | 0.787 | 0.151 | 0.048 |
| **tie 2, K 1 (default)** | **0.761** | **0.123** | **0.053** |
| tie 3, K 1 | 0.745 | 0.108 | 0.067 |
| tie 3, K 0.7 | 0.761 | 0.119 | 0.059 |
| K 1.5 | 0.761 | 0.136 | 0.056 |
| K 2.5, K_hi 20 | 0.707 | 0.114 | 0.112 |
| K 3, K_hi 20, cone 0.3–1.0 | 0.690 | 0.105 | 0.134 |

v1 (fully strict) froze at joint limits: random_joystick progress 0.56, stuck 0.41.
`gamma_tie` is a better lever than `K`.

## 4. Known weaknesses (honest)

* **Boot pose plus lost wrist axis** (`zero_lost` ablation: q = 0, rotate about a4×a5) gives
  0.56 / 0.34. J2 and J3 both sit on their limits there, so the relaxed-K fallback produces it
  partly with off-axis motion. The same result appears with or without the attraction.
* **The per-tick NLP itself does not find second-order escapes.** See the ablation above. Exact
  singular escapes rely on the analytic lookahead IK, which needs a spherical wrist. Its
  position half is a 4-step local Newton (with a table seed for q3), so it can be imperfect far
  from the seed; it is only a bias inside the null space.
* **Off-axis motion at joint limits** is a deliberate trade, and most of the remaining off comes
  from there. In a 60-episode attribution (`offsrc.py`), more than 90 % of the off motion happens
  in ticks where the position-block probe fired, typically J5 at ±90°. Ticks without a block
  have off/cmd ≈ 0.003. Stricter settings reduce off only a little and raise stuck sharply (see
  the Pareto table).
* **joint_limit_roll segment 0** (pushing the roll into the J6 limit): after J6 stops, the arm
  keeps rolling with J1 and J4 at about 70 % with off 0.13 (β ≈ 0.5), rather than stopping dead
  as the scenario note prefers. A tighter cone stops it, but raises stuck in the sweep.
* **elbow_stretch segment 0 is 0.67:** J5 reaches its −90° limit before the elbow reaches the
  boundary, so the outward motion is limited by the wrist, not by stretch.
* **Exact-singular escape is not instantaneous.** wrist_lost_dir_exact needs about 0.3–0.5 s of
  J4 swing before tracking reaches full speed. Releasing during the swing gives a small brake-out
  (segment 1: 0.050 / 0.089).
* `qdd_pk` saturates at `a_max = 25 rad/s²` in singular and limit scenarios, which is below the
  jerky threshold of 30. Lowering `a_max` to 15 costs nothing measurable except drift
  (0.0003 → 0.0014).
* Drift is not exactly 0: up to 3e-4 m-equivalent while braking from the last commanded velocity
  at `a_max`.
* The ms figures were measured while the machine ran at load 45–60 on 16 cores (other jobs), so
  they are pessimistic.

## 5. Production / C++ / ROS 2 port

* **Dependencies.** Python: numpy only. scipy was used only to validate `box_lsq`. In C++:
  Eigen. The box-QP is about 80 lines of active-set code; OSQP, qpOASES or a small dense
  BVLS would also do. Pinocchio could replace the hand FK and Jacobian but is not needed for a
  6R arm.
* **Size.** About 450 lines of Python for the solver. A C++ port is estimated at about
  800–1000 lines: FK and Jacobian 80, IK 120, box-QP 120, servo step 250, params and ROS 300.
  That is 2–3 days including tests ported from the benchmark scenarios.
* **Compute.**
  - Python, measured at a load average of about 50: median about 1.5–2.4 ms, p99 3–7 ms
    (sweep ms_p99_max is in the tables below). `n_iter=1` is about 25 % faster with identical
    metrics.
  - Per tick: 1 SVD (6×6), 2–3 FKs, 2–3 small box-QPs of at most 12 variables, and, near a
    singularity only, 5 FKs for the IK.
  - In C++ this should be about 20–50 µs.
* **ROS 2 node.** A 100 Hz wall timer runs `step(q_cmd, twist)` and publishes
  `sensor_msgs/JointState` (Joint1..6). The input is a `geometry_msgs/TwistStamped` in
  base_link; convert from world with `R_world_base`. Add a command timeout: zero twist after
  0.2 s, which re-anchors the target (zero drift).
  - When measured joint feedback appears, compare it with the internal `q_out`. On divergence,
    `step()` already re-syncs because `q ≠ q_out` triggers `reset`. A proper closed loop would
    feed measured `q` into the Jacobian but keep the commanded `q` as the trust-region centre.
  - Collision checking from the prior-art FCL code can be added as extra linear rows or bounds
    in the same QP (`n·J_p dq ≥ −d/dt`), which is the main reason to keep the QP formulation.
* **Parameters.** Tune `gamma_tie` and `K` with the operator: they set the "slow down versus
  deviate" feel at joint limits.

## 6. Files

* `solver.py` is the solver.
* Tooling:
  - `diag.py`: per-tick internals of one scenario or `sweep:<i>`;
  - `tune.py`: parallel scenarios plus sweep for parameter lists;
  - `psweep.py`: parallel sweep;
  - `offsrc.py`: attribution of off motion;
  - `ablation_scenarios.py`: exact-singularity starts;
  - `boxqp_test.py`: QP check against scipy;
  - `runall.sh`.
* `results_solver.json` and `sweep_solver.json` are the official runs.

## 7. Final official results

Commands, run from the scratchpad root:
`python3 bench/run.py cands/nlp_pose/solver.py --segments --json cands/nlp_pose/results_solver.json`
`python3 bench/sweep.py cands/nlp_pose/solver.py --n 150 --json cands/nlp_pose/sweep_solver.json`

```
scenario               progre    off  stuck  drift  qd_pk vel_vi qdd_pk  jerky lim_vi    nan   smin pos_er ori_er ms_p99
nominal_translate       1.000  0.000  0.000  0.000  0.632      0  7.188      0      0    ok   0.112  0.000  0.000  2.083
    segs: 0:1.000/0.000 | 1:1.000/0.000 | 2:1.000/0.000 | 3:1.000/0.000 | 4:1.000/0.000 | 5:1.000/0.000 | 6:1.000/0.001
nominal_rotate          1.000  0.000  0.000  0.000  0.661      0  6.618      0      0    ok   0.115  0.000  0.000  2.238
    segs: 0:1.000/0.000 | 1:1.000/0.000 | 2:1.000/0.000 | 3:1.000/0.000 | 4:1.000/0.000 | 5:1.000/0.000 | 6:1.000/0.000
wrist_cross             1.000  0.000  0.000  0.000  0.800      0  8.011      0      0    ok   0.000  0.000  0.000  4.728
    segs: 0:1.000/0.000 | 1:1.000/0.000
wrist_lost_dir          0.813  0.146  0.045  0.000  1.478      0 25.000      0      0    ok   0.003  0.009  0.345  4.919
    segs: 0:0.810/0.145 | 1:1.001/0.221
wrist_lost_dir_exact    0.813  0.037  0.139  0.000  1.478      0 25.000      0      0    ok   0.000  0.004  0.283  4.689
    segs: 0:0.825/0.037 | 1:0.050/0.089
boot_zero               0.987  0.001  0.000  0.000  1.478      0 25.000      0      0    ok   0.000  0.000  0.034  4.471
    segs: 0:1.000/0.000 | 1:1.000/0.000 | 2:1.000/0.000 | 3:0.931/0.004 | 4:1.000/0.000 | 5:1.000/0.000
elbow_stretch           0.809  0.103  0.003  0.000  1.478      0 25.000      0      0    ok   0.017  0.230  0.360  4.182
    segs: 0:0.669/0.116 | 1:0.989/0.243 | 2:0.996/0.009 | 3:1.000/0.000
shoulder_pass           0.753  0.002  0.000  0.000  1.478      0 25.000      0      0    ok   0.013  0.010  0.001  4.457
    segs: 0:0.731/0.003 | 1:0.786/0.001 | 2:0.446/0.034
joint_limit_roll        0.866  0.159  0.001  0.000  0.504      0 13.171      0      0    ok   0.098  0.079  0.695  3.221
    segs: 0:0.912/0.131 | 1:0.623/0.376 | 2:0.979/0.019 | 3:1.000/0.000
random_joystick         0.791  0.135  0.018  0.000  1.477      0 25.000      0      0    ok   0.036  0.585  1.353  4.185
    segs: 0:1.000/0.000 | 1:1.000/0.000 | 2:1.000/0.000 | 3:1.000/0.000 | 4:1.000/0.000 | 5:1.000/0.000 | 6:0.883/0.135 | 7:1.048/0.065 | 8:0.831/0.350 | 9:0.509/0.248 | 10:0.336/0.176 | 11:0.453/0.343 | 12:0.385/0.298 | 13:0.081/0.119 | 14:0.883/0.245 | 15:1.057/0.025 | 16:1.000/0.001 | 17:1.000/0.000 | 18:1.000/0.000 | 19:1.000/0.000 | 20:0.986/0.058 | 21:0.120/0.154 | 22:0.311/0.125 | 23:1.006/0.105 | 24:0.914/0.159 | 25:0.306/0.280 | 26:0.906/0.251 | 27:0.395/0.245 | 28:0.740/0.256 | 29:0.310/0.310 | 30:0.974/0.092 | 31:0.999/0.332 | 32:0.956/0.390 | 33:0.970/0.217 | 34:1.012/0.009 | 35:1.000/0.000 | 36:1.000/0.000 | 37:1.000/0.000 | 38:1.000/0.000 | 39:1.000/0.000 | 40:1.000/0.000 | 41:1.000/0.000 | 42:1.000/0.000 | 43:1.000/0.000 | 44:0.765/0.185 | 45:0.402/0.356 | 46:-/- | 47:1.000/0.000 | 48:0.221/0.217 | 49:0.312/0.266
random_joystick_fast    0.835  0.141  0.003  0.000  1.478      0 25.000      0      0    ok   0.000  0.316  0.339  4.848
    segs: 0:1.000/0.000 | 1:1.000/0.000 | 2:1.000/0.000 | 3:1.000/0.000 | 4:0.227/0.201 | 5:0.956/0.068 | 6:1.000/0.000 | 7:0.939/0.033 | 8:0.433/0.223 | 9:0.991/0.001 | 10:0.898/0.132 | 11:0.865/0.223 | 12:1.030/0.011 | 13:0.880/0.226 | 14:0.997/0.065 | 15:0.964/0.037 | 16:0.872/0.277 | 17:0.487/0.224 | 18:0.904/0.046 | 19:0.168/0.168 | 20:0.451/0.286 | 21:0.641/0.309 | 22:0.973/0.096 | 23:0.612/0.239 | 24:0.444/0.298 | 25:0.949/0.241 | 26:1.025/0.084 | 27:0.562/0.241 | 28:0.997/0.049
```

```
{
 "n": 150,
 "nan": 0,
 "episodes_with_lim_viol": 0,
 "episodes_with_vel_viol": 0,
 "progress_mean": 0.7611421756790594,
 "progress_p10": 0.44723738662032375,
 "progress_min": 0.0,
 "off_mean": 0.12345200410276784,
 "off_p90": 0.23505973222979565,
 "off_max": 0.38489528010712615,
 "stuck_mean": 0.0525947934524439,
 "drift_max": 0.0003096887377674121,
 "qdd_pk_p90": 25.00000000000002,
 "jerky_total": 0,
 "ms_p99_max": 6.2442210319568385
}
```

Calibration on the same harness: dls_baseline gives sweep 0.751 / 0.321 / stuck 0.039 /
jerky 53, and pinv_naive explodes (lim_viol in the thousands on the random scenarios).
