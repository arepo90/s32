# fwd_dynamics: forward-dynamics (FZI cartesian_controllers style) servo for dicerox

Files (all in this directory):
- `solver.py`: the candidate. Implicit-Euler forward dynamics plus five additions, all measured below.
- `solver_pure.py`: textbook FZI-style FD (explicit, 10 sub-steps, isotropic spring, no additions). This is the
  reference and ablation. It was left by the interrupted attempt; I re-ran it and did not change it.
- `fastkin.py`: fast FK and Jacobian (all dicerox joint axes are +/-z, so each joint is a planar column mix).
  It also parses the URDF `<inertial>` blocks to build the link inertia matrix M(q).
- Diagnostics: `diag.py` (tick traces), `tune.py` (parallel multi-config scenarios plus sweep), `worst.py`
  (worst sweep episodes), `driftdiag.py`, `chatter.py` (joint-velocity reversal count), `ablation_log.txt`.
- Final runs: `results_solver.json`, `sweep_solver.json`, `results_solver_pure.json`, `sweep_solver_pure.json`
  (plus `final_*.txt`, which hold the console tables).

## 1. Method

The joint stick never goes through a Jacobian inverse. The arm is treated as a virtual mechanical system pulled by a
Cartesian spring-damper toward a target pose that the stick drives. Everything happens in the weighted twist space
`W = diag(1,1,1,L,L,L)` with `L = 0.25 m`, the same space the benchmark uses.

```
target  <- target (+) twist*dt                          stick integrates into a pose (SE(3), base frame)
e       = W * pose_error(target, fk(q)),  |e| <= leash   leash: target dragged back toward the arm
F       = K(c) e + D(c) (W twist - Jw qd)                spring + damper; W twist is a velocity feed-forward
tau     = Jw^T F + tau_lim(q) + tau_wrist(q, qd)         (Jw = W J, geometric J at Link6)
M_v qdd = tau - Dq qd - alpha M_v qd                     M_v = mscale * M_link(q) + diag(armature)
```

**Integration.** One linearly-implicit (backward) Euler step per 10 ms tick. The spring is linearised inside the
tick: `e(q + h qd+) ~ e - h Jw qd+`.

```
(M_v (1/h + alpha) + Dq I + Jw^T D Jw + h Jw^T K Jw) qd+ = M_v qd / h + Jw^T (K e + D W twist) + tau_lim + tau_wrist
```

The left matrix is SPD for every q because `M_v > 0`, so the solve never fails and nothing is inverted that can
become singular. Explicit sub-stepping (the FZI way, `solver_pure.py`) needs about 10 sub-steps per tick to stay
stable at useful stiffness. The implicit step is unconditionally stable and costs one 6x6 solve.

**Honest equivalence.** With the stiffness used here (`h k J^T J >> M_v/h` away from singularities), the implicit
FD step is a damped least-squares (Levenberg-Marquardt) step. Its damping matrix is `M_v (1/h + alpha) + Dq`, which
is inertia-weighted and configuration dependent, and it carries momentum `M_v qd / h`. Away from singularities it
behaves like resolved-rate control with feed-forward. Along directions where `sigma` is small, the `M_v/h` term
dominates, so those directions move only slowly, driven by the small `J^T F` component and by momentum. This is the
"graceful singularity behaviour" FD is known for. It is DLS-like damping, not a different kind of physics. The
measurements show the virtual-inertia choice matters little at our stiffness (link inertia x0.3 vs a constant
0.003 or 0.03 diagonal: sweep progress within 0.005). A heavy virtual mass is very bad, because lag becomes
tracking error: constant 0.3 kg m^2 gives scenario mean progress 0.61 and shoulder_pass 0.21.

**Additions over textbook FD.** All were measured; the ablations are in section 5.

1. **Direction-preserving (anisotropic) stiffness.** `K = k_par c c^T + k_perp (I - c c^T)`, where c is the unit
   weighted command (D the same way). With `k_perp > k_par`, the equilibrium of the virtual system prefers moving
   along the stick over moving sideways when the command is only partly feasible. When the stick is released, the
   spring is isotropic `k_hold`.
2. **`tau_perp` (forget sideways error).** The part of the stored error orthogonal to the current command is a past
   deviation, and correcting it is itself sideways motion. It decays with `tau_perp = 0.1 s`.
3. **Joint stops as unilateral constraints (active set).** Each joint has a discrete-time braking envelope
   `v <= a h (sqrt(1/4 + 2 d/(a h^2)) - 1/2)`. A joint whose solved velocity would exceed its envelope is held on
   it, and the rest of the arm re-solves the same SPD system. The stop's reaction torque redistributes the motion
   instead of bending the Cartesian direction the way per-joint clipping does.
4. **Wrist re-orientation potential.** `J^T F` is exactly zero along the wrist's lost direction, so pure FD never
   starts the needed J4 swing. Near J5 = 0, the solver computes the orientation demand
   `u = w_cmd + w_err * e_rot`. It projects u orthogonal to a4 (`u_p`) and finds the J4 turn `phi` that puts a5
   on `+/- u_p`. Both are usable because J5 rotates both ways. The branch is chosen by the clipped feasible swing
   with both J4 and the counter-rotating J6 inside limits, with hysteresis. A PD spring then acts on the J4/J6
   counter-rotation coordinate `n = (e4 - (z4.z6) e6)/sqrt2`, which is exact null motion at J5 = 0. It is gated
   by `exp(-(q5/0.25)^2)` and by the size of the lost part of the demand. This second-order information is
   exactly what `J^T F` lacks.
5. **Rayleigh momentum damping `alpha M_v`.** Without it, momentum carries the arm back and forth across the
   stretched-elbow singularity when the stick pushes past max reach (J3 velocity reversals of +/-1.3 rad/s).
   Velocity reversals over the 150-episode sweep: alpha 0: 824, alpha 15: 296, alpha 20 (default): 258,
   alpha 30: 218. For comparison, dls_baseline: 70 and solver_pure: 1731. Cost: nominal off rises from 0.002 to 0.006.
6. **Release.** With the stick released, the target snaps onto the arm (`tau_rel = 5 ms`) and the limit-repulsion
   potential is switched off, because it would fight pose holding and show up as drift. Drift is now at most 0.003
   (m-equivalent) per episode, from residual momentum braking at `amax`.

Clamps applied after the solve: acceleration `|dqd| <= amax*h` and velocity `|qd| <= vmax`, both by uniform
(direction-preserving) scaling. Then the braking envelope and the position clip. qdd_pk is therefore at most about
15 rad/s^2 (the jerky threshold is 30), and vel_viol and lim_viol are 0 by construction.

## 2. Singularity, limit and boundary behaviour

- **Wrist (J5 = 0).**
  - Feasible crossing (`wrist_cross`): progress 1.000, off 0.005. The SPD damping keeps the J4/J6 rates bounded,
    and the anisotropic spring prefers the J5 motion that the stick actually asks for. Full speed through.
  - Lost direction: pure FD does nothing useful (ablation `w_k=0`: `wrist_lost_dir_exact` progress 0.30, off 0.29).
    With the potential, J4 swings at up to vmax with J6 counter-rotating, so the EE barely moves. This takes about
    1 s for the 90 deg, and J5 then tracks. Result: `wrist_lost_dir` 0.86/0.15 and `wrist_lost_dir_exact` 0.82/0.06.
  - Limitation: the needed swing is about 90 deg and the J4/J6 range is +/-90 deg. After the swing, J4 sits near
    its limit. In `wrist_lost_dir`, the tracking motion then drifts J4 into that limit, and off rises to about 0.2
    for the last second. The other branch would have drifted away from its limit (tested only as a diagnostic: 0.81/0.08).
    Both branches tie at decision time, and a one-step lookahead did not separate them, so no rule picks it. Not tuned.
  - Boot pose q = 0 (`boot_zero`): 0.99/0.03, no NaN, nothing special needed.
- **Elbow stretch / workspace boundary.** The FD equilibrium for an unreachable target is the closest reachable
  pose. The gradient vanishes at full stretch, so the arm approaches the boundary asymptotically and never needs
  infinite joint speed. The small leash (8 mm-equivalent) is what makes the reverse command work immediately:
  `elbow_stretch` segment 2 (inward) has progress 0.98 and the scenario has stuck 0. With a 30 mm leash, stuck rises to 0.23
  because the stored outward error must unwind first. Alpha damping removes the boundary chatter.
  Folded elbow (q3 near 0): handled by the same damping; `boot_zero` starts there.
- **Shoulder (wrist centre on the J1 axis).** J1 would need about 5 rad/s. The velocity clamp scales all joints
  uniformly, so direction is kept and speed drops. The arm also drifts the wrist centre away from the axis, which
  restores speed. `shoulder_pass` 0.86/0.09.
- **Joint limits.** Braking envelope plus active set; lim_viol = 0 everywhere. `joint_limit_roll` segment 1 (roll
  into the J6 stop plus +z) gives 0.56/0.33. The z part is tracked. The roll part is impossible, and some of it leaks
  as J4/J1 compensation. Without the active set, sweep off is 0.206 instead of 0.163.
- **Velocity limits.** Uniform scaling, so `vel_viol` is 0. `qd_pk` is 1.5 only during saturation (wrist swing,
  shoulder).

## 3. Lag / compliance vs tracking (measured)

There is one dominant trade-off curve. Its knobs are the stiffness ratio `k_perp/k_par`, `tau_perp` and the leash.
Points below are 60- or 150-episode sweeps, given as progress / off / stuck.

| setting | sweep prog | off | stuck | notes |
|---|---|---|---|---|
| solver_pure (explicit, isotropic, leash 30 mm) | 0.83 | 0.28 | 0.015 | drift 0.03, 1731 reversals, p99 up to 10.6 ms |
| isotropic 3000, leash 8 mm, no tau_perp | 0.85 | 0.17 | 0.01 | |
| **default (ratio 3.3, tau_perp 0.1, leash 8 mm)** | **0.80** | **0.16** | **0.02** | |
| ratio 3.3, no tau_perp | 0.73 | 0.13 | 0.03 | |
| ratio 6.7, tau_perp 0.1 | 0.79 | 0.12 | 0.04 | 60 eps |
| ratio 10, leash 30 mm | 0.70 | 0.16 | 0.10 | big leash: stored error comes out as off |
| tau_perp 0 (forget sideways error immediately) | 0.93 | 0.24 | 0.01 | 60 eps |
| dls_baseline (reference) | 0.75 | 0.32 | 0.04 | jerky 53 |

- **Leash.** A larger leash means more catch-up (progress) but also more off, and sticking at the boundary
  (elbow stuck 0.23 at 30 mm). The stored error is executed later, in whatever direction the arm finds.
- **Spring/damper gains.** Lower gains mean more lag. Nominal off rises (k_par 1000: 0.015). The arm also lags
  behind saturated motions (shoulder_pass 0.69 vs 0.86).
- **Virtual inertia.** Small inertia gives crisp tracking. Large inertia (0.3 constant) gives large lag, and with
  that lag a much worse result everywhere.
- **Choice.** The defaults are the point that beats dls_baseline on progress, off and stuck on both the seed 5 and
  seed 11 sweeps, while halving its off. To favour "do not move sideways" more, raise `k_perp/k_par` (ratio 6.7:
  off 0.12, progress 0.79, stuck 0.04). To favour progress, use `tau_perp=0` or isotropic K.

## 4. Tunables (defaults baked into make_solver)

| param | default | meaning |
|---|---|---|
| k_par / d_par | 3000 / 60 | spring/damper along the command (weighted space) |
| k_perp / d_perp | 10000 / 120 | spring/damper orthogonal to the command |
| k_hold / d_hold | 10000 / 200 | spring/damper with the stick released |
| leash | 0.008 | max weighted pose error (8 mm or 0.032 rad) |
| tau_perp | 0.1 s | forgetting time of the sideways error (-1 = off, 0 = instant) |
| tau_rel | 0.005 s | release snap of the target onto the arm |
| mscale, armature | 0.3, 0.004 | M_v = mscale * M_link(q) + armature (`m_const` overrides with a constant diagonal) |
| dq, alpha | 0.02, 20 /s | joint damping, Rayleigh momentum damping |
| amax, brake_a | 15, 10 rad/s^2 | acceleration clamp, braking deceleration before stops |
| lim_band, lim_k | 0.15 rad, 2.0 | soft limit-repulsion potential (only while the stick is active) |
| active_set | True | joint stops as constraints in the solve |
| w_k, w_d, w_q5, w_e0, w_err, w_margin, w_sat | 1, 0.08, 0.25, 0.1, 1, 0.05, 1 | wrist potential: gain, damping, J5 activation width, demand threshold (rad/s), error weight, limit margin, max swing per step |

## 5. Ablations on the defaults (150-episode sweep; full output in ablation_log.txt)

| variant | scen. mean prog/off | sweep prog/off/stuck | key effect |
|---|---|---|---|
| default | 0.893 / 0.078 | 0.803 / 0.163 / 0.022 | |
| w_k = 0 (no wrist potential) | 0.843 / 0.098 | 0.802 / 0.161 / 0.022 | wrist_lost_dir_exact 0.82 -> 0.30 |
| active_set = False | 0.879 / 0.098 | 0.803 / 0.206 / 0.038 | off +26 % |
| tau_perp off | 0.864 / 0.061 | 0.734 / 0.125 / 0.033 | progress -0.07 |
| alpha = 0 | 0.893 / 0.075 | 0.806 / 0.159 / 0.020 | about 3x more velocity reversals (boundary chatter) |
| isotropic K (k_perp = k_par) | 0.916 / 0.138 | 0.879 / 0.248 / 0.005 | elbow_stretch off 0.27 |
| leash 0.03 | 0.902 / 0.130 | 0.873 / 0.239 / 0.015 | elbow stuck 0.23 |
| m_const 0.3 (heavy constant M_v) | 0.611 / 0.164 | 0.677 / 0.209 / 0.016 | lag everywhere |

## 6. Known weaknesses (plainly)

- **Lost directions are not recovered quickly.** The small leash means command lost during the wrist swing is not
  caught up, so `wrist_lost_dir*` peaks at about 0.82-0.86 progress. About 1 s at vmax is spent swinging J4. A
  bigger leash catches up, but at the price of off and boundary sticking.
- **Wrist branch is a tie at decision time** (see section 2). There is no lookahead, and the +/-90 deg J4/J6 range
  makes the post-swing configuration marginal.
- **Partly infeasible commands give a compromise, not a clean stop.** The anisotropic spring reduces the sideways
  part but cannot remove it. Sweep off is 0.16, half of DLS but not 0. This is the fundamental limit of a local
  gradient/FD method: it only sees the instantaneous force field. "Stop exactly when infeasible" would need a QP
  with explicit direction constraints.
- **Not a pose tracker.** The 8 mm leash and the sideways-error forgetting mean that pos_err/ori_err against the
  ideal integrated command grow over long infeasible stretches. This is intentional for a velocity stick, but it
  means the solver does not return to the "true" target after a limit.
- **Near-singular motions can still involve reversals** (258 in the sweep vs 70 for DLS). They are smooth
  (qdd <= 15 rad/s^2), but motors see more direction changes than with a heavily damped DLS.
- With measured feedback, the momentum state `qd` would need care. Open-loop integration of its own command is assumed.

## 7. Production / C++ / ROS 2

- Dependencies: Eigen only. It needs a 6x6 LDLT or Cholesky (SPD), FK/J, and an M(q) from the URDF inertials.
  Pinocchio could supply FK/J/M (CRBA) directly, but it is not required: the hand-rolled version is about 80 lines.
  No QP solver is needed. The active set is at most 6 re-solves of shrinking SPD systems.
- Compute: Python step p99 is about 0.5-1.4 ms (`ms_p99` column). In C++ with fixed-size Eigen, the expected
  time is about 10-30 us per tick. That is 100 Hz with large headroom, so 500 Hz-1 kHz is also possible.
- C++ port effort: about 400-500 LOC (fastkin about 120, inertia about 40, servo about 250), plus tests. Roughly
  1-2 days including a parity test against this Python version, replaying the bench scenarios and comparing joint
  streams to 1e-9.
- ROS 2 node:
  - Subscribe the joystick twist (`geometry_msgs/TwistStamped`, base_link).
  - Run a 100 Hz wall timer with step() and publish `sensor_msgs/JointState` on /joint_states. The output is the
    integrated command, as today.
  - On a stale twist (more than 100 ms), feed zero, which triggers the release snap. No freeze logic is needed.
  - Parameters: the table above, exposed as ROS params. Expose `k_perp/k_par`, `tau_perp` and `leash` as the
    operator-feel knobs.
  - Reset on (re)start from `initial_positions` (q = 0 boot pose is fine).
  - Self-collision from the prior art (`self_collision.py`) can enter as additional unilateral constraints in the
    same active-set solve (clearance-rate rows), or as repulsive torques. Both fit the FD structure naturally.
- If real joint feedback arrives later: keep integrating the command (FD state), and use feedback only for a
  bounded correction of the target leash. Do not feed measured q into the momentum state.

## 8. Final results (re-run with the exact commands; verbatim tables are in final_*.txt)

solver.py scenarios:

| scenario | prog | off | stuck |
|---|---|---|---|
| nominal_translate | 1.000 | 0.006 | 0 |
| nominal_rotate | 1.000 | 0.005 | 0 |
| wrist_cross | 1.000 | 0.005 | 0 |
| wrist_lost_dir | 0.860 | 0.145 | 0.032 |
| wrist_lost_dir_exact | 0.824 | 0.061 | 0.097 |
| boot_zero | 0.991 | 0.025 | 0 |
| elbow_stretch | 0.809 | 0.121 | 0 |
| shoulder_pass | 0.859 | 0.090 | 0 |
| joint_limit_roll | 0.832 | 0.139 | 0 |
| random_joystick | 0.822 | 0.143 | 0.002 |
| random_joystick_fast | 0.827 | 0.116 | 0.008 |

Across all scenarios: lim_viol 0, vel_viol 0, jerky 0, NaN none, qdd_pk <= 15, drift <= 0.002, ms_p99 <= 1.2 ms.

solver.py sweep (n = 150):

| progress mean | off mean | stuck | drift_max | jerky | lim / vel / nan | ms_p99_max |
|---|---|---|---|---|---|---|
| 0.803 | 0.163 | 0.022 | 0.0033 | 0 | 0 / 0 / 0 | 1.13 |

solver_pure.py sweep (n = 150): progress 0.828, off 0.278 (max 2.97), stuck 0.015, drift_max 0.030, ms_p99_max 10.6.
dls_baseline on the same sweep: progress 0.751, off 0.321, stuck 0.039, jerky 53.
