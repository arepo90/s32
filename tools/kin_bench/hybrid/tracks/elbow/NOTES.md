# Elbow / boundary / shoulder track (report graft #6) on qp_dik

Solver: `hybrid/elbow/solver.py` (base `cands/qp_dik/solver.py`), diff in `hybrid/elbow/graft.diff`.
Every feature is a make_solver flag that defaults ON; with all four flags off the solver is the base
(apart from elbow_q3 = 2.97289 from the URDF instead of 2.9727 when `elbow_urdf` is on).

## Features (params)

| flag (default) | what | tunables |
|---|---|---|
| `elbow_urdf=True` | q3* = 2.9728899 by golden-section search on |wrist centre - J2 origin| over J3 (`_stretch_angle`) and overrides `elbow_q3`. | - |
| `elbow_recentre=True` | q inside the one-sided keep-out band (q0 or a resync): the band bound toward q3* becomes a NEGATIVE rate (toward the near edge), `min(v_rc, k_rc * penetration)`, ramped by `a_rc`. Only while the stick is active (released = no motion). One-sided bound, not a cost, so a faster inward command is free. | `v_rc=0.3` rad/s, `k_rc=3`, `a_rc=5` rad/s^2 |
| `elbow_probe=True` | q0 within `elbow_tie` of q3*: branch latch on the first commanded tick (`_elbow_latch`). Near branch is canonical. A command with an outward (reach-increasing) component never changes the start side. Otherwise the two-sided probe along +/- the stretch mode can only VETO the near branch (far is taken iff near is rejected and far is not). | `elbow_tie=0.02` |
| `sh_escape=True` | shoulder escape (`_shoulder_bias`): wrist centre (near) on the J1 axis + lateral demand v_lat. Soft cost `mu_sh*gate*(e_r.Jwc qd - r)^2` pushes the wrist centre radially to radius |v_lat|/sh_w1 so J1 gets a lever. Gate: need = |v_lat|/(rho*sh_w1) (like the base swing gate), J1 room, and off when the command itself drives the wrist centre radially through the axis. Side: the current side once rho > sh_lock, else latched from the two-sided probe (`_sh_probe_side`). | `mu_sh=2, sh_w1=1, sh_need0=1, sh_need_w=1, sh_demand=0.03, sh_kr=4, sh_vr=1, sh_j1room=0.1, sh_rfrac=0.5, sh_lock=0.01, sh_rot=0, sh_j1hold=True` |
| (shared) | `_probe_side`: null_escape two-sided probe, extended: rejects a side on second-order retreat beyond `pr_ret` or if ANY near-singular weighted sigma (< `pr_sig_e`) has slope < -`pr_sig_tol`. `own=` mode (the one being escaped) is judged at the probe end point instead of by local slope (|sigma| is V-shaped, so a start a few mrad past the singularity saw a false negative slope on the crossing side). Ranks progress, then headroom. | `pr_step=0.1, pr_ret=0.004, pr_sig_e=0.06, pr_sig_tol=0.02, pr_eps=0.01` |

Why the shoulder escape avoids null_escape's failure on shoulder_wrist: the probe directions are
radial wrist-centre moves (J2/J3 only), not the singular vector. At the shoulder the singular vector
is J1 + wrist counter-rotation, which keeps the wrist centre on the axis and is what spun J4/J6 to
their limits for 0 progress.
`sh_j1hold`: a side's J1 room also counts the J1 travel available while the wrist holds the tool
orientation against that J1 turn (J4/J5/J6 limits). This fixed a 0.44 -> 0.01 case (wrist near the
J4 limit) on the shoulder set.

## Hook points in the base (for the merger)

1. `__init__` signature: new params after `neo_xi` (block marked `[ELBOW TRACK, graft #6]`); attribute
   block after `self.C = ...`; `if elbow_urdf: self.elbow_q3 = self._stretch_angle()` and
   `self._cmd_active = False` BEFORE `self.reset(...)`.
2. `reset`: two lines after `self.elbow_side = ...`: `self.sh_side = 0.0`, `self._elbow_pending = ...`.
3. `_bounds`: after the elbow keep-out lines and BEFORE the acceleration box:
   `if self.elbow_recentre: self._recentre(q, lb, ub)` (edits lb[2]/ub[2] in place).
4. `step`: after the swing-bias H/g update and BEFORE `lb, ub = self._bounds(q)`:
   `self._cmd_active = not released`; `_elbow_latch(q, v, Vt, S, pj)` when pending and not released
   (needs the SVD `Vt, S` of `J*Wp`); `sh = self._shoulder_bias(q, z, pj, pe, J, v, S, H, g)` when
   not released (adds to H[:6,:6], g[:6]). `_elbow_latch` must run before `_bounds` (it sets
   `elbow_side`, which `_bounds` reads).
5. `self.info` gains `sh`.
6. New methods between `_unwanted_ratio` and `step`: `_stretch_angle, _recentre_target, _recentre,
   _shoulder_geom, _probe_side, _elbow_latch, _sh_probe_side, _shoulder_bias`.

## Interactions with other tracks

- boot: q = 0 has J3 = 0 (folded, far from q3*), so the elbow latch / recentre never fire there.
  The shoulder escape gates on the wrist centre being near the J1 axis with a lateral demand; it
  can fire at boot only if boot poses put the wrist centre on the J1 axis. If the boot track adds
  its own J2/J3 unfolding bias, both are soft costs added to H/g and will sum.
- wrist: the shoulder escape is a soft radial wrist-centre row (J1-J3 only) and does not touch
  J4-J6 directly; `sh_rot=0` keeps a rotation command from opening it. The wrist track's own bias
  and this one are independent additive terms. `_probe_side` is generic (takes directions); a wrist
  track adding its own probe could reuse it (note the `band` and `own` args).
- hygiene: `oor_q0` (q0 outside limits) is not handled here. `_recentre` only edits lb/ub[2] before
  the acceleration box and the hard URDF guard, so a hygiene clamp after `_bounds` composes. If the
  hygiene track changes `reset` to clip q0, the `_elbow_pending` / `elbow_side` lines should use the
  clipped q0.
- `elbow_urdf` changes elbow_q3 by +0.00019 rad vs the base default; harmless but visible in diffs
  of band edges.

## Results

Full gates (`g_full.txt`, `full.json`; base = hybrid/base_qp_dik_full.json):

| gate | base | elbow | note |
|---|---|---|---|
| shoulder_wrist.progress | 0.238 FAIL | **0.680 PASS** | whip 39.8 -> 27.5 |
| push_inward.each | 1.0/.939/.932/.922 | same | all >= 0.90 (target) |
| holdout.stretch_wrist_combo | 0.842 | 0.867 | gates.py flags it REGRESS only because the key has no 'progress' in it; higher is better |
| holdout.reverse_at_boundary | 0.606 | 0.606 | = base (episode mean incl. 3 s pinned at the boundary) |
| visible.shoulder_pass | 0.884 | 0.969 | same REGRESS-label quirk |
| visible.progress / holdout.progress | 0.8955 / 0.7837 | 0.9032 / 0.7883 | |
| boot_random.progress | 0.536 | 0.544 | still FAIL (boot track) |
| sweep77.progress_mean / stuck | 0.8243 / 0.0171 | 0.8231 / 0.0205 | -0.0012; attributed to sh_escape (off: 0.8240 / 0.0174) |
| trap.spec_traps / strict | 8 / 1 | 9 / 1 | new spec trap id 1116 (cfg 62, limit +x, J5 pinned at its lower limit, q3 = 3.37 far branch): 0.162 -> 0.134, caused by sh_escape; same config's 1117/1118/1119 improve .867/.950/.342 -> .931/.987/.493. strict trap 1175 is the base's own |
| violations | 0 | 0 | everywhere |
| zero_stop.stop_qdd | 20 | 20 | |

Still failing, all out of scope for this track and unchanged from base: boot_random, boot_yaw.translation_m,
fine.whip_max/progress_min, j6_hold.creep_m, oor_q0.ok, trap.strict_traps (=1, base also 1).

Own probes (scripts in this dir):
- `stress_band.py` (sustained outward pushes, random starts incl. inside the band and within elbow_tie of q3*,
  6 s push / 0.5 s release / 4 s push): 0 crossings of q3*, 0 violations over 4 x 45-60 cases (seeds 3,5,7,11).
  A previous version of the latch (headroom-first ranking) crossed once (seed 7 case 38: J2 near its 0 limit made
  the far branch look roomier along the singular vector); fixed by the near-canonical / outward-never-switches rule.
- `chk_exact.py` (12 axis commands x exact-stretch / exact-shoulder starts, 1.5 s each, base -> elbow):
  stretch 0.776 -> 0.832 (inward -z 0.19 -> 0.87), stretch+straight wrist 0.714 -> 0.759 (inward 0.08 -> 0.88),
  q3*+0.01 start inward 0.19 -> 0.85 (the own-mode endpoint test), shoulder straight wrist 0.782 -> 0.820
  (+/-y 0.22 -> 0.45). Known losses: stretch+straight wrist +/-rx 0.84 -> 0.60 - the base got 0.84 only because the
  test start 2.97289 sits 6e-8 rad on the FAR side of q3*, so the base stayed on the far branch (where inward later
  drives J3 to its limit); the near branch is deliberately canonical. Shoulder bent wrist (q1=.4, q4=.3, q5=.6)
  +y 0.68 -> 0.35 (but -y 0.78 -> 0.98): the probe rejects the better side because the command has a radial
  component (first-order retreat); see below.
- `sh_set.py` (15 random exact-shoulder poses x lateral+/lateral-/mixed/random, 1.5 s): base 0.459 mean /
  0.099 min -> 0.726 / 0.080; lateral 0.241 -> 0.658.
- step timing (`chk_exact.py`): p50 1.0 ms, p99 1.6 ms (loaded machine). Probe ticks add ~3 SVDs once per latch.

## Tried and dropped (all measured on sh_set.py, mean progress)
- side by J1 lever after the probe step, |W J1(qp).ch|: 0.667 (vs 0.715 previous probe). Fixed the bent-wrist
  case, broke J1-limit cases.
- orientation-holding probe direction (wrist cancels the J2/J3 rotation): 0.685-0.695.
- damped reachability F(qp) of the command as the side criterion: 0.693-0.695.
- 12-step (0.6 s) kinematic DLS look-ahead per side: 0.726 vs 0.727 without; ~2.4 ms extra on the latch tick.
  Kept out (`solver_exp_roll.py` holds that experiment).
- soft quadratic re-centre pull instead of the one-sided bound: brakes fast inward motion
  (stretch_wrist_combo 0.87 -> 0.52-0.76).

## Files
- `solver.py` final; `graft.diff` vs cands/qp_dik/solver.py; `solver_g4.py` = state of the interrupted previous
  attempt (before sh_j1hold, the own-mode probe fix and the near-canonical latch); `solver_exp_roll.py` = experiments.
- `g_full.txt`/`full.json` final full run; `g6.txt` final quick run; `g_base.txt` base quick run.
