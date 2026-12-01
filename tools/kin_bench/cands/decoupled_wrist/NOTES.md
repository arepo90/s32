# decoupled_wrist: a kinematically decoupled Cartesian velocity servo

Candidate file: `solver.py` (one file, numpy only, ~400 non-blank lines). Final defaults are baked into
`make_solver`. Final runs: `results_solver.json` / `.txt` (run.py --segments) and
`sweep_solver.json` / `.txt` (sweep.py --n 150). There is also an extra check with a seed the
benchmark did not tune on: `sweep_seed11.txt` (with the DLS reference in `sweep_seed11_dls.txt`).
Diagnostics: `diag.py` (per-tick trace), `segdiag.py` (per-segment summary), `sweepdiag.py`,
`offsrc.py` (attributes progress/off losses to solver regimes), `tune.py` (parallel parameter
screen), `findjerk.py`. `old/` holds earlier iterations. They are not candidates.

## 1. Method

### 1.1 Kinematic decoupling (velocity level)
The J4, J5 and J6 axes meet at the wrist centre `p_wc` (the J5 origin), so J4-6 cannot move `p_wc`.
In wrist-centre twist coordinates the Jacobian is block lower-triangular:

```
v_wc = v - w x (p_ee - p_wc)              EE twist [v; w] -> wrist-centre linear velocity
[v_wc]   [Ja    0 ] [qd_a]                Ja  = [z_i x (p_wc - p_i)]_{i=1..3}  (3x3, metres)
[ w  ] = [Jwa  Jww] [qd_w]                Jwa = [z1 z2 z3],  Jww = [a4 a5 a6]  (unit axes)
```

The servo therefore solves two 3x3 problems:
1. arm: `Ja qd_a = v_wc`, which gives `w_arm = Jwa qd_a`;
2. wrist: `Jww qd_w = w - w_arm`.

Each sub-problem has its own SVD and its own singularity treatment. An arm (elbow or shoulder)
singularity changes only `qd_a`. The wrist then sees the resulting `w_arm` and compensates for it
exactly, so orientation is unaffected. A wrist singularity changes only the achieved `w`, and the
coupling step (1.3) re-solves the arm so that translation is unaffected.

### 1.2 Per-sub-problem solve (`_solve_sub`)
`A = U S V^T` (3x3). Mode i with task coordinate `b_i = u_i . b`:
- **strong** (`sigma_i >= sig_w`): exact gain `1/sigma_i`.
- **weak** (`sig_floor < sigma_i < sig_w`): the exact inverse direction `v_i/sigma_i`, *time-scaled
  on its own* so that this mode alone needs at most `beta*vmax`. The mode slows down but never bends.
  It is not DLS damping, which bends the direction toward the healthy modes. Near a wrist
  singularity this is precisely the "exact path" in the J4/J5 polar picture below.
- **lost** (`sigma_i <= sig_floor`): gain 0.
- **SNS locking**: if a joint would exceed its *position-tight* braking bound, it is pinned at that
  bound and the remaining columns are re-solved (up to 3 passes). The solve is returned in affine
  form `x = Op b + c0` for the fixed lock set and gains, which the coupling solve needs.

### 1.3 Exact coupling (`_decoupled`)
With the gains and locks fixed, `K = Jww Op_w` is the wrist's "achievable" projector, `E = I - K`
is its lost part, and `M = Jwa Op_a [r]x`. The achieved angular velocity then satisfies

```
w_ach = E (Jwa(Op_a v + c_a) + M w_ach) + K w + Jww c_w
=>  (I - E M) w_ach = E m0 + K w + Jww c_w          (3x3 linear solve; damped if det < 0.05)
```

The arm is then solved for `v_wc = v - w_ach x r`, so the **EE translation stays exact even when
the wrist cannot deliver part of `w`**. This is the coupling term that a naive decoupled scheme
gets wrong. A naive fixed-point iteration oscillated here: the loop gain was about -0.4 at the
wrist_lost_dir pose and +6.7 at the boot pose, which is why the step is an exact linear solve.
There are two passes (gains refreshed), then a final consistent re-solve so that the lock sets
match the coupled right-hand side.

### 1.4 Choosing the joint velocity (direction fidelity)
Every tick builds up to three candidate joint-velocity vectors:
- **A** = the exact decoupled inverse (only modes below `sig_floor` dropped, no locking), uniformly
  scaled to fit the vmax *and* braking position bounds. Its direction is exactly the commanded
  direction (minus truly lost modes). It slows into singularities and limits instead of bending,
  like SNS task scaling.
- **B** = the selective solution of 1.2-1.3 (weak modes time-scaled individually, locks, coupling),
  uniformly scaled to vmax. It is faster, but it can bend when a weak mode carries a large part of
  the command.
- **C** (only when some joint is pinned on a position bound) = the coupled weighted least-squares
  projection `min |W(J qd - c)|` over the free joints (6xk SVD, SNS re-locking). When J5 is pinned,
  for example, the decoupled split would dump the whole error into orientation, and the coupled
  projection is the best-aligned motion available. Earlier tests: the sweep went from
  0.755 progress / 0.151 off / 0.14 stuck to 0.787 / 0.152 / 0.08.

The solver then searches the blend `(1-mu) A + mu X` (X = B, or C when locked), mu on a 41-point
grid, for the maximum of `along - kappa * off` in the benchmark's weighted twist metric
(angular x 0.25 m), predicted with the 6x6 Jacobian. It moves only if that score is above 0.
`kappa` is the single operator-feel knob: with kappa = 1, motion is accepted only when it is more
along the stick than across it. (`kappa=None` switches to the older threshold gate
`gate_hi` / `gate_lo`.)

### 1.5 Output stage
Clamp to the braking bounds, then apply a uniform acceleration limit on dq (`a_max` = 20 rad/s^2,
or `a_dec` = 25 when slowing toward rest), clamp to the bounds again, and finally hard-clip to the
URDF limits. The braking bound is the exact discrete profile `v dt/2 + v^2/(2 a_brk) <= d`. With
the old `min(sqrt(2ad), d/dt)` a joint arrived at the limit at 0.4 rad/s and produced one 34 rad/s^2
tick. A `try/except` wraps the solve; on any numerical failure the output decelerates to rest and
never emits NaN.

## 2. Singularity and limit handling

| Case | Treatment |
|---|---|
| **Wrist (J5 ~ 0)** | Lost axis `n = a4 x a5` (a4 and a5 are always orthogonal, so n is well defined). Away from the singularity, the n-component is a weak wrist mode. Inverting it exactly (`qd6 = w_n / sin q5`, `qd4 = -cos q5 * qd6`) follows the straight line in the (q5 cos q4, q5 sin q4) "tilt plane". Time-scaled to vmax, this is optimal steer-and-go: J4 swings at full rate toward the commanded rotation while J6 counter-rotates as null motion, and J5 takes over as alignment improves, all with zero unwanted motion. **Steering override** applies when `|sin q5| < s_band` (0.12) and either `|sin q5| < s_tie` (2e-3, an exact tie) or the exact-path J4 direction cannot reach alignment within the J4/J6 limits. The weak mode is then dropped and an explicit null motion is added: `qd4 = d*min(v_steer, k_steer*remaining)`, `qd6 = -qd4/cos q5`, bounded by the J4/J6 braking bounds and scaled by the lost-command magnitude. **Deterministic tie-break**: for each direction d = +/-1, compute the J4 rotation that aligns a5 with the commanded tilt line (mod pi, since J5 can go either sign) and the fraction of it that fits the J4 and J6 limits. Pick the smallest residual misalignment, then the smaller rotation, then d = +1. Wrist flips are never used. |
| **Elbow (q3 ~ 2.9729 stretched)** | `q3*` is computed from the URDF at start-up by golden-section search on the wc reach. It is a **branch keep-out**: q3 never comes within `m_elbow` (0.12 rad) of `q3*` from whichever side it starts on, through a braking position bound. Outward pushes slow smoothly, first by weak-mode time scaling and then by braking, and stop. Inward commands are never blocked: at `q3* - 0.12` the radial singular value is still about 0.03, and the measured inward progress is 0.958 (elbow_stretch segment 2). The folded side is the J3 lower limit (q3 = 0). |
| **Shoulder (wc on the J1 axis)** | A weak arm mode. It is followed exactly and time-scaled (candidate A, or B's weak scaling), so it saturates while preserving direction: shoulder_pass reaches 0.72 progress with 0.019 off. Below `sig_floor_arm` (1e-4 m) the tangential component is dropped. There is no null-steering for an *exact* shoulder singularity (see weaknesses). |
| **Joint limits** | Discrete braking bounds at `a_brk` = 8 rad/s^2 plus 0.003 rad margin; SNS locking inside each sub-problem; the coupled projection C when locked; the kappa selection; the final clamp. lim_viol = 0 in every run. |
| **Velocity** | `vmax*0.98` (1.47 rad/s). Uniform scaling only, so direction is preserved; weak modes get a per-mode budget `beta = 0.95`. vel_viol = 0 everywhere, and qd_pk = 1.470. |

## 3. Tunables (defaults)
- `kappa` (1.0): the progress versus unwanted-motion knob. Measured on sweep150:

  | kappa | progress | off | stuck |
  |---|---|---|---|
  | 1.0 (default) | 0.771 | 0.120 | 0.131 |
  | 1.25 | 0.743 | 0.096 | 0.173 |
  | 1.5 | 0.702 | 0.072 | 0.227 |
  | 2 | 0.655 | 0.047 | 0.282 |
  | 3 | 0.593 | 0.026 | 0.351 |

- `sig_w_arm` (0.05 m) and `sig_w_wrist` (0.3): the weak-mode thresholds. Results are insensitive
  to them because A and B are blended anyway.
- `sig_floor_arm` (1e-4) and `sig_floor_wrist` (1e-3): the lost-mode floors.
- `s_band` (0.12) and `s_tie` (2e-3): the steering band and tie band. An s_band of 0.25 fired the
  override far from the singularity and produced unwanted motion.
- `k_steer` (4), `v_steer` (1.45) and `w_ref` (0.15): the steering gains.
- `a_max` (20), `a_dec` (25), `a_brk` (8), `m_lim` (0.003) and `m_elbow` (0.12). An m_elbow of 0.08
  slows the inward start (elbow_stretch drops to 0.64).
- `n_couple` (2), `lock_ls` (True), `lam6` and `sig6` (0.02).

## 4. Results (final defaults; numbers are in results_solver.txt and sweep_solver.txt)
- Nominal translate and rotate: 1.000 progress, 0.002 off. wrist_cross: 1.000 / 0.003 at full speed
  through J5 = 0.
- wrist_lost_dir: 0.80 / 0.13. wrist_lost_dir_exact: 0.80 / 0.03. boot_zero: 0.97 / 0.005.
- elbow_stretch: 0.75 / 0.08, with the inward segment at 0.958. shoulder_pass: 0.72 / 0.02.
- joint_limit_roll: 0.89 / 0.18.
- random: 0.785 / 0.172. random_fast: 0.803 / 0.110.
- No NaN, no limit or velocity violations, no jerky ticks. qdd_pk is at most 25 (`a_dec`).
- Drift is 0 on every visible scenario. The largest drift in the sweep is 0.14 mm-equivalent: the
  joints decelerate at up to 25 rad/s^2 after the stick reaches zero. Command p99 is about 1 ms.
- sweep150 (seed 5): 0.771 progress, 0.120 off, 0.131 stuck. The DLS reference gives
  0.751 / 0.321 / 0.039.
- sweep150 seed 11 (not tuned on): 0.809 / 0.123 / 0.098. The DLS reference gives
  0.797 / 0.299 / 0.024.
- **Where losses come from** (offsrc.py, sweep150). Ticks with no joint on a position bound carry
  49% of the commanded motion at 0.965 progress and 0.016 off. Ticks with a joint pinned on a
  position bound (the J4, J5 and J6 limits of +/-90 deg, the J1 limits, the J3 keep-out) carry 50%
  of the commanded motion at 0.586 progress and 0.230 off. They account for 0.114 of the 0.120 mean
  off and 0.206 of the 0.229 lost progress. **The singularity handling is no longer the
  bottleneck; joint limits of a non-redundant arm are**, and there the only real choice is the
  kappa trade-off.

## 5. Known weaknesses (honest)
1. **No redundancy means joint limits dominate.** With a +/-90 deg wrist, J5 and J4 often pin. A
   pinned joint makes the command infeasible: the servo either stops (stuck) or moves off-axis.
   Stuck of 0.13 in the sweep is higher than DLS (0.04). That is the price of the 2.7x lower off.
   It is a policy choice set by kappa, not a numerical failure.
2. **wrist_lost_dir carries 0.13 off.** The exact path drives q4 toward +90 deg, which is the J4
   limit. The last ~1.2 s then runs with J4 pinned on the coupled projection, at cos about 0.97. The
   early phase is inherently slow: a lost axis needs about 1 s of J4 swing, and stuck is 0.16-0.19
   on the lost-direction scenarios.
3. **The stretched-elbow keep-out costs reach.** The arm never gets closer than 0.12 rad of q3 to
   full stretch (only about 1.3 mm of wrist-centre reach), and it never crosses to the other elbow branch. On the far
   branch (q3 > q3*), outward commands stop at q3* + 0.12.
4. **An exact shoulder singularity** (wc exactly on the J1 axis, sigma below 1e-4) drops the
   tangential component. There is no J1 null-steering equivalent of the wrist tie-break. It is
   rare: wc on the J1 axis is a measure-zero set, but the boot pose is only 2.8 cm away.
5. **Decoupling versus coupled 6x6.** In the free regime, decoupling is exact and needs only 3x3
   SVDs. When a sub-problem saturates, the decoupled split puts the whole deficit in one subspace,
   which is the wrong metric. The solver therefore handles the coupling explicitly (1.3) and, when
   pinned, falls back to the coupled 6x6 weighted projection (C). The steady state is a hybrid, not
   pure decoupling.
6. **Open loop.** The servo integrates its own command and has no pose leash. Pose error against
   the ideal integral is 1 mm on nominal paths, and only the joint-limit-blocked scenarios
   accumulate large pos_err / ori_err (for example random at 0.34 m and 2.98 rad), because those
   commands were not executed. A CLIK leash would add settle drift; I left it out.
7. **The blend uses a first-order prediction** of the achieved twist (6x6 J times qd). Over a 10 ms
   tick, the second-order effects near J5 = 0 are small but non-zero.

## 6. Production, C++ and ROS 2 notes
- **Compute**: one FK, two 3x3 SVDs (cached per tick), about 10 tiny 3x3 solves, one 6x6 Jacobian
  and a 41-point vectorised blend search; a 6x5 SVD only when locked. Python median is about
  0.7 ms and p99 about 1 ms per tick; C++ with Eigen would be about 10-30 us. No QP solver is
  needed; the SNS locking and blend search replace one.
- **C++ port**: about 600-800 LOC with Eigen (`JacobiSVD<Matrix3d>`, `Matrix<double,6,6>`). FK from
  URDF via `urdf` / `kdl_parser`, or Pinocchio for FK and Jacobians. Estimate 2-3 days including
  unit tests that replay this benchmark's scenarios against the Python reference (golden files
  from `diag.py`).
- **ROS 2**: a single `rclcpp` node with a 100 Hz wall timer. It subscribes to `TwistStamped`
  (base_link; convert world-frame sticks with `R_world_base`) with a command timeout that ramps to
  zero, and publishes `JointState` on `/joint_states`. It integrates its own command from the boot
  pose q = 0, which is handled cleanly (boot_zero 0.97 / 0.005). Parameters map 1:1 to the
  constructor arguments; expose `kappa` as the operator-feel knob. A status topic can expose
  `override` (wrist reconfiguring), the lock set (which joint blocks) and the chosen blend mu and
  gate, so the operator UI can say "J5 at limit" instead of silently stopping.
- **Before hardware**: add a measured-position sanity check (resync the integrator if the firmware
  lags), a self-collision veto (the prior-art FCL damper can wrap the final qd), and per-joint
  vmax / a_max from the motor specs.
