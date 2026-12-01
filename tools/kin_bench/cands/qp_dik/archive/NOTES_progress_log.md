# qp_dik: constrained-QP differential IK servo (WORK IN PROGRESS)

Status log (kept up to date so an interruption loses little):
- [session 2] Found v0 from the interrupted attempt (qp.py Goldfarb-Idnani dual active set, solver.py
  QP over [qdot, s_lin, s_ang] + selective damping + CLIK leash + J4/J6 swing preference).
  qp.py verified vs SLSQP on 300 random QPs (max error 7e-12). v0 baseline numbers re-run:
  random_joystick progress 0.57 / stuck 0.195, shoulder_pass 0.22, wrist_lost_dir 0.39,
  wrist_lost_dir_exact 0.64, elbow_stretch 0.68, ms_p99 up to 8 ms (too slow).
  Next: diagnose random_joystick stalls, speed up, then sigma-min damper experiments.
- [session 2] v1 rewrite (solver.py; v0 kept as solver_v0.py): fast own FK (64 us), sqrt-profile limit
  dampers, weak SDLS damping (lam_max 0.01) since the velocity box already bounds qdot, decoupled
  wrist-demand for the swing gate (joint M-matrix solve caused false swings at the SHOULDER), q5 gate.
  LAPACK potri for H^-1 (np.linalg.inv/solve(A,I) hit a multithreaded OpenBLAS path: 6 ms p99 on the
  loaded box). Now ms_p99 ~1.3 ms. shoulder_pass 0.05 -> 0.77, nominal/wrist_cross 0.999.
- beta_ref (reference advances by predicted motion J qd instead of s v): huge win on stuck (0.068 -> 0.011
  visible, 0.12 -> 0.026 sweep40). Reason: with beta=0 the CLIK term keeps demanding the pose the QP chose
  NOT to reach (e.g. orientation it had to give up at the J5 limit), which the QP then answers by slowing down.
- rho (slow-down cost) trades progress vs off nearly linearly: rho 0.1/0.3/1/3 -> vis prog .817/.857/.887/.902,
  off .043/.058/.078/.091; sweep40 prog .706/.761/.811/.836 off .082/.104/.133/.152.
- Quadratic slack formulation is equivalent to  off^2 + rho/(1+rho) * shortfall^2, which keeps moving even when
  the feasible motion is mostly OFF-direction (theta > 45 deg). Added a two-pass "unwanted-motion ratio"
  adaptation (adapt/u0/u1/rho_lo): if the first solve's unwanted/along ratio is large, re-solve with a
  smaller rho. Dropping a whole commanded group (roll blocked, lift continues) is not counted as unwanted.
- NEO sigma_min damper experiment (neo=True, linearised finite-difference d sigma_min/dq row, xi=0.5,
  si=0.03, ss=0.005): wrist_cross 0.999 -> 0.300 progress (stuck 0.67) - it turns the wrist singularity into a
  WALL, exactly the failure the user had; boot_zero 0.98 -> 0.75 with off 0.27 (forced escape motion);
  shoulder/elbow unchanged. With si=0.06/xi=1 worse still. Conclusion: OFF by default. The only
  singularity treated as a wall is the stretched elbow (keep-out band on q3), where a wall is correct.
