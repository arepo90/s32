# null_escape: SDLS core with active reconfiguration toward lost directions

Files (all in this directory):
- `solver.py` is the primary solver. It follows the stated operator priorities ("move in the commanded direction or not at all").
- `solver_permissive.py` is the same algorithm at a second operating point (`beta_lim=1.0`). When a joint is pinned at a limit it keeps moving along the feasible part of the command, which gives more progress, less stuck time and more off-motion.
- Final results: `results_solver*.json` and `sweep_solver*.json`, plus the text in `_final_run_*.txt`. `_ref_sweep_dls.txt` is the DLS baseline sweep for comparison.
- Tools: `trace.py` (per-tick trace of a scenario), `trace_sw.py` (the same for a sweep episode), `tune.py` / `evalq.py` (parallel parameter scans), `diag_cat.py` (attributes along/off/stuck to tick categories), `chatter.py` / `chatter_ep.py` (counts velocity reversals while the stick is held constant), `extra_scenarios.py` (my own generality scenarios: exact shoulder, exact stretch, symmetric wrist tie, boot pose with a lost-direction command, folded elbow).

## Method (one 100 Hz tick)

Notation: `W = diag(1,1,1,L,L,L)` with L = 0.25 m (the metric's weighting), `Jw = W J`, `c = W*twist`, `c_hat = c/|c|`.

1. **Reference and CLIK with a one-sided anti-windup leash.** The reference pose integrates the command. The error `e = ref (-) FK(q)` is weighted and split into a component along `c_hat` and a component perpendicular to it.
   - The along component is clamped to `[0, leash_along]`. A negative along error means the arm is ahead, and it is dropped. This is what stops windup and stops the arm sticking when the command reverses at a boundary.
   - The perpendicular component is clamped to `leash_perp`.
   - The reference is reset to the clamped error every tick.
   - `x = c + K*e*min(1, |c|/c_ref)`. Catch-up along the command is capped at `catchup_frac*|c|`. The fade near zero stick makes the output roughly linear in the command during release.
   - Stick exactly zero means: return q, drop the reference and zero the velocity memory. Drift is therefore exactly 0.
2. **Weighted SVD** `Jw = U S V^T`. Modal demands are `x_i = u_i.x` and operator demands are `c_i = u_i.c`.
3. **Per-mode gains:**
   - When `sigma_i >= sigma_e`, the gain is exact: `x_i/sigma_i`.
   - When `sigma_i < sigma_e`, the gain is SDLS-damped: `g_d = sigma/(sigma^2 + lam^2)` with `lam^2 = lam_max^2 (1-(sigma/sigma_e)^2)`.
   - **ESCAPE** applies when the operator's demand fraction `|c_i|/|c|` exceeds about `delta0..delta1`. A two-sided probe is run along `d = +/- v_i` (FK plus Jacobian at `q + s_p d`):
     - `prog = (FK displacement along c_hat)/s_p`. This contains first- **and second-order** effects: a self-motion gives 0, bending a stretched elbow inward gives > 0, and bending it with an outward command gives < 0.
     - `F(q) = sum_i (u_i.c_hat)^2 sigma_i^2/(sigma_i^2+eps^2)` is the fraction of the commanded direction that lies in the well-conditioned range: a commanded-direction manipulability. `dF = F(q+s_p d) - F(q)` is its finite-difference directional gradient along the null motion.
     - `head` is the travel available along d before a joint limit, ignoring joints with less than a 5% share of d.
     - `slope = d sigma_i/ds` along d, taken from a local 0.01 rad step.
   - A side is **allowed** only if all of the following hold: `prog >= -ret_tol` (no second-order retreat), `head > h_min`, `dF > -dF_tol`, and `slope > -sig_tol`. The last condition means the escape may not drive the arm deeper into the singularity it escapes, which kills crossing and chatter at the stretched elbow.
   - The decision is **deterministic and lexicographic**:
     1. Keep the previous escape direction (hysteresis) unless the other side's progress is clearly better.
     2. Otherwise take the side with larger progress (this is the first-order pinv sign when sigma is not tiny).
     3. Otherwise the side with more joint headroom (ratio > 1.3).
     4. Otherwise the larger dF.
     5. Otherwise a canonical sign: the largest component of v_i positive.
     Steps 3 to 5 are the **exact-tie** handling: q exactly singular, zero gradient.
   - Escape motion is `w*|x_i|*fade / max(sigma_i, sigma_floor)` along d. This is a clamped pseudo-inverse: at full stick the reconfiguration runs at roughly vmax, and it shrinks linearly with the stick. The weight `w` is a smooth product of the demand, the probe-allowed weights, and a fade-in across `[sigma_floor, sigma_e]`, so the gain is continuous. The remainder `(1-w)` stays SDLS-damped.
4. **Ratio cap (direction fidelity).** Each mode i has an achieved fraction made of a cappable part `r_d,i = sigma_i*g` and an escape part `r_e,i`. The common cap `rho` maximises `[along(rho) - beta*off(rho)]/along(1) - mu*(1-rho)^2`, where along and off are computed in closed form from the orthonormal modal decomposition. Normalising by `along(1)` makes the decision depend on the off/along ratio. The `mu` term makes `rho` continuous in q. Without it, the healthy modes switched bang-bang between full speed and zero. The escape part is never capped, because it is the reconfiguration and is mostly self-motion. In effect, the healthy modes slow down to match the worst-achieved demanded mode instead of bending the path: "move in the direction the stick says or not at all".
5. **Limits:**
   - Uniform scaling to `v_frac*vmax` (direction-preserving).
   - Exponential-approach position bounds per joint: `|qd| <= min(vmax, k_lim*headroom, headroom/dt)`.
   - If a joint violates its bound, it is saturated SNS-style and the free joints are re-solved with the same modal machinery and `beta_lim`. The escape self-motion is carried through the re-solve.
   - The SNS result is blended (sigmoid of the score difference, `uni_blend`) with a **uniform direction-preserving slow-down** of the main motion, scored with the same along-minus-beta-times-off criterion. Of the two candidates, the more faithful one wins.
   - A final hard clip.
6. **Uniform acceleration blend** at `a_max = 25 rad/s^2`. This scales `qd - qd_prev` as a whole, so the direction of the change is kept. A NaN guard holds position.

Cost per tick: 1 FK+J and 1 SVD, plus 4 FK+J and 2 SVDs per escape candidate (rare), plus up to a few 6x5 SVDs in SNS. Python, single process: median about 1.4 ms, p99 about 2.1 ms, worst about 2.5 ms in a random-input stress test. The sweep's `ms_p99_max` of 4.0 to 4.6 ms was measured while the machine was at load average about 35 from other jobs.

## Singularity handling

- **Wrist (J5 = 0).** The null motion is J4/J6 counter-rotation: `prog = 0` (pure self-motion) and `dF > 0`, so the escape is allowed. With J5 slightly off zero, the first-order sign picks the pinv direction. At J5 exactly 0 the headroom tie-break picks the side whose J4 travel fits the limits; for `wrist_lost_dir_exact` with q4 = 0.8 it picks J4 decreasing. J4 swings at about 1.47 rad/s with zero EE motion. The ratio cap holds the healthy part until J5's axis turns toward the commanded axis. Then the normal solve drives J5, and the along leash catches up the lag at up to 1.5x the stick speed.
  - `wrist_cross` (feasible) has no lost demand, so no escape runs, and it keeps 1.00 progress and 0.001 off through sigma = 0.
  - Fundamental limit on this arm: the J4, J5 and J6 limits are +/-90 deg. A 90-degree J4 swing ends at the limit, J6 counter-rotates near its limit, and the 1.5 rad lost-direction rotation ends with J5 near its limit. Progress therefore tops out at about 0.81 to 0.84 in the two lost-direction scenarios.
- **Elbow.**
  - Inward command at full stretch: bending gives second-order inward progress, `dF > 0` and a positive sigma slope, so the escape is allowed. The direction is the headroom side (q3 decreasing). `x_stretch_in` gives 1.00/0.07 starting exactly at q3 = 2.9727. In `elbow_stretch` segment 2 (inward after pushing out), the arm moves at once: 1.15/0.02.
  - Outward command near or at stretch: `prog < 0` (retreat) and the sigma slope is negative, so the escape is disabled. The SDLS damping approaches the boundary asymptotically and never crosses it.
  - Folded elbow (q3 near 0) coincides with the J3 lower limit, so the joint-limit machinery handles it. `x_folded` gives 0.99/0.07. `boot_zero` gives 0.99/0.01.
- **Shoulder (wrist centre on the J1 axis).** The null mode is a J1 swing plus wrist compensation. Close to the axis, the clamped pinv plus uniform velocity scaling gives an exact-direction slow-down limited by J1's 1.5 rad/s. As the wrist centre moves off the axis, catch-up restores progress: `shoulder_pass` gives 0.94/0.04. Exactly on the axis (`x_shoulder_exact`), the escape swings J1 to turn the arm plane toward the lateral command: 0.95/0.08.
- **Joint limits.** Exponential approach, so there are never violations: lim_viol = 0 everywhere, including starts outside the limits. SNS saturation and re-solve are blended with a uniform slow-down by the along/off score. `beta_lim` sets how much off-motion is tolerated while a joint is pinned. Joint limits, not singularities, are the dominant blocker on this arm; the +/-90 deg J5 and J4/J6 limits are the usual ones. In the sweep, about 60% of stuck ticks happen with a joint saturated.
- **Velocity limits.** Uniform scaling preserves direction. vel_viol = 0 and qd_pk = 1.47.

## Tunables (defaults in `solver.py` DEFAULTS)

| Group | Parameters |
|---|---|
| Near-singular band | `sigma_e` 0.06, `lam_max` 0.05 |
| Escape | `sigma_floor` 0.05 (escape speed is about \|x_i\|/sigma_floor), `delta0`/`delta1` 0.12/0.30 (demand onset), `s_probe` 0.10 rad, `ret_tol` 0.004, `dF_tol` 0.02, `sig_tol` 0.02, `eps_sig` 0.01, `head_ratio` 1.3, `h_min` 0.05, `h_cap` 2.5 |
| Direction fidelity | `beta` 2.0 (singular modes), `beta_lim` 1.5 (joint-limit re-solve; 1.0 in `solver_permissive.py`), `mu` 0.3 (softness of the cap), `uni_blend` 0.03 |
| CLIK | `k_pos`/`k_ori` 4, `leash_along` 0.1 (set 0 for a pure velocity feel with no catch-up), `leash_perp` 0.003, `catchup_frac` 0.5, `c_ref` 0.05 |
| Limits and smoothness | `k_lim` 6, `v_frac` 0.98, `a_max` 25, `lp_alpha` 1 (low-pass off; it did not help) |

Sensitivity: `sigma_floor`, `sigma_e`, `delta` and `s_probe` barely move the results. `beta_lim`, `beta` and `mu` move the solver along a progress / off / stuck frontier.

| Setting (sweep, 60 episodes) | progress | off | stuck |
|---|---|---|---|
| `beta_lim` 1.0 | 0.850 | 0.130 | 0.102 |
| `beta_lim` 1.2 | 0.833 | 0.115 | 0.115 |
| `beta_lim` 1.5 | 0.79 to 0.80 | 0.09 | 0.15 |
| `beta_lim` 2.0 | 0.753 | 0.066 | 0.185 |
| DLS baseline | 0.765 | 0.292 | 0.037 |

The uniform-slow-down blend moved this whole frontier outward compared with SNS alone.

## Measured (final, 150-episode sweep, seed 5)

| Solver | progress mean | off mean | off p90 | stuck | jerky | lim/vel/NaN | drift |
|---|---|---|---|---|---|---|---|
| solver.py | 0.763 | 0.098 | 0.198 | 0.174 | 0 | 0 | 0 |
| solver_permissive.py | 0.819 | 0.142 | 0.308 | 0.119 | 0 | 0 | 0 |
| dls_baseline (reference) | 0.751 | 0.321 | 0.566 | 0.039 | 53 | 0 | 0 |

`progress_min = 0` comes from an episode whose stick is zero the whole time; DLS shows the same. The episode with stuck = 1.0 (#144) is a legitimate outward push at the stretched elbow from the over-stretched branch. DLS gets 0.20 progress there with 0.39 off.

## Known weaknesses (honest)

- **Stuck is higher than DLS** (0.17 vs 0.04 in the sweep for the primary file). This is by design: off-motion is penalised harder than slowing. Most stuck ticks are commands pushing into a joint limit (mainly the +/-90 deg wrist joints) or outside the workspace, plus the deliberate pure-reconfiguration phase of a lost-direction escape, which is about 0.6 s for a 90-degree J4 swing. `solver_permissive.py` trades some of this back.
- **Residual small velocity reversals** while the stick is held constant: about 110 to 125 events (amplitude around 0.1 rad/s) over 60 sweep episodes, against 25 for DLS. They come from SNS set toggling at a limit combined with double singularities (stretched elbow plus straight wrist plus J2 at its limit). The acceleration blend keeps `qdd_pk` at 25 rad/s^2 or below and jerky = 0. Escape flipping across the stretched elbow was found and fixed (sigma-slope gate). The SNS toggling was not fully eliminated.
- **Catch-up surges.** After an escape or a saturation, the along-leash catch-up runs at up to 1.5x the stick speed. That is why progress can exceed 1 in some segments. Set `leash_along=0` if the operator wants a pure velocity servo.
- The escape uses a probe step of 0.1 rad: a finite-difference, second-order look-ahead. It is heuristic: the score is lexicographic, not an optimisation over a horizon. In exotic multi-singular states, two modes can escape at once.
- When a joint is pinned, `beta_lim` chooses between slowing down and moving with some orientation drift. No single value is right for every operator.
- The open-loop command integration assumes the motors follow. With real feedback, the CLIK reference should be closed on measured q.

## Production / C++ / ROS 2 notes

- Dependencies: Eigen only (6x6 JacobiSVD or a fixed-size BDCSVD; FK is analytic for six revolute joints). No QP is needed. Pinocchio is optional for FK/J and saves about 60 LOC. If an exact LP for the max-speed exact-direction velocity is wanted later, a small dense solver such as OSQP or qpOASES could replace the uniform scaling and SNS, but it is not required.
- Estimated C++ size: about 600 to 800 LOC (solver about 450, kinematics about 80, parameters and status about 100). Effort: about 2 to 3 days including unit tests that replay `bench/` traces bit-for-bit against the Python version.
- Compute in C++: about 20 to 40 us per tick, including the worst case of 2 escape candidates (5 extra FK+J and 2 extra SVDs).
- ROS 2 integration: drop-in replacement for the `_cartesian_step` of `arm_teleop/sdls_servo.py`, keeping the node's I/O (`~/delta_twist_cmds` in, `/joint_states` out at 100 Hz).
  - Run it in a `rclcpp` wall timer on a dedicated `MutuallyExclusiveCallbackGroup`. Use a lock-free latest-twist buffer and a command timeout that sets the twist to zero; zero twist means hold, with exact zero drift.
  - Publish a `~/status` code from `info`: escape active, joint saturated, or rho < 1 (slowing for direction fidelity).
  - Parameters map one-to-one from DEFAULTS, and they can be made dynamic through a parameter callback.
  - Keep the CLIK reference reset on zero stick and on a mode switch to joint jog or planner execution.
Status log (newest last):
- Previous interrupted attempt left only diag_svd.py (modal decomposition of each
  scenario's command at q0). Re-ran it; numbers reused for the design below.
- Design v1: weighted SVD core; per-mode gains (exact above sigma_e, SDLS damping
  below); "escape" modes (sigma small AND operator command has a large component on
  u_k) get a clamped pseudo-inverse gain 1/max(sigma, sigma_floor) whose SIGN is
  decided by a 2-sided FK/Jacobian probe along +/-v_k (second-order progress +
  commanded-direction achievability gain + joint headroom + hysteresis).
  Ratio-capping trades along vs off (beta) so under-achieved modes slow the rest
  instead of bending the path. SNS-style joint-limit saturation + uniform velocity
  scaling + uniform acceleration blend. CLIK with one-sided anti-windup leash.
- v1 run: nominal/wrist_cross perfect; exact-wrist case initially stuck (probe preferred
  the J4 side that runs into its limit) -> probe decision made lexicographic
  (progress, then headroom, then dF, then canonical) with hysteresis.
- Bang-bang chatter of the ratio cap (rho flipping 0/1 when the healthy motion has a
  fixed off/along ratio) -> added -mu*(1-rho)^2 regulariser: rho now continuous.
- Bug: ratio cap zeroed the escape self-motion when its tiny first-order ratio was
  positive (deadlock at q4=0.613 in wrist_lost_dir_exact with beta=3) -> escape
  modes are never capped.
- CLIK perpendicular leash 0.01 -> 0.003, along leash 0.04 -> 0.02 (catch-up surges and
  perpendicular corrections were showing up as "off").
- Sweep attribution (diag_cat.py): off comes mostly from ticks where a joint is
  saturated at a position limit (SNS re-solve) and secondarily from escape ticks.
- Uniform-slow-down alternative blended with the SNS re-solve (by along-beta*off score):
  improves the off/stuck/progress frontier vs SNS alone (sweep60: p .793 off .091 stuck .154
  vs SNS-only at similar off).
- Escape kept through the SNS re-solve (was dropped when any joint saturated -> boot pose
  lost-direction command produced J1 motion with off 0.5). Headroom ignores joints with
  <5% share of the escape direction.
- Chatter hunt (chatter.py = velocity reversals during constant stick): escape could flip
  across the stretched elbow -> escape now requires the escaped singular value not to
  drop at the probe (sig_tol); fade-in of escape weight across [sigma_floor, sigma_e];
  BUG fixed: a weakly-active escape mode carried its full damped part exempt from the
  ratio cap -> on/off switching. Now damped part always cappable, only escape part exempt.
  Reversals 196 -> 140 (DLS baseline: 25).
