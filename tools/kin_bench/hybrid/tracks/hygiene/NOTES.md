# hygiene track: stop-don't-creep (#2) + robustness hygiene (#8) + info()

Solver: `hybrid/hygiene/solver.py`. Diff against `cands/qp_dik/solver.py`: `graft.diff`.
Every feature sits behind a flag that defaults ON: `stop_creep`, `hygiene`. The tunables are make_solver params.

## Final gate results (full run, `g_full_final.txt` / `full.json`)

| gate | base | hygiene | |
|---|---|---|---|
| j6_hold.creep_m (<=0.01) | 0.1226 | **0.0009** | target met |
| oor_q0.ok | 0 | **1** | target met |
| nan_twist.ok | 1 | **1** | target met |
| visible.progress (>=0.88) | 0.8955 | 0.8808 | pass, thin margin |
| holdout.progress (>=0.78) | 0.7837 | **0.7698 FAIL** | inherent, see below |
| trap.spec_traps (<=60) | 8 | **69 FAIL** | see below |
| trap.strict_traps (==0) | 1 | 1 | same case (id 1175) as the base |
| boot_yaw.progress (>=0.60) | 0.6083 | 0.6083 | unchanged |
| boot_random.progress | 0.536 | 0.594 | better, still below 0.75 |
| sweep77.progress_mean (>=0.80) | 0.824 | 0.8085 | pass |
| push_inward / chatter / zero_stop / violations | | unchanged | pass |
| visible.off / holdout.off / sweep77.off / trap.off | .077/.139/.146/.131 | .070/.118/.131/.109 | less sideways motion everywhere |

Flags off (`{"stop_creep": false}`): the card is identical to the base except `oor_q0.ok` = 1. So the #8 hygiene changes cost nothing (`g_nostop.txt`).
Timing: step p50 0.93 ms, p99 2.1 ms; info() p99 0.11 ms (`test_hyg.py`).

## #2: stop, don't creep, at a pinned joint

Hook: the adapt block multiplies the rho factor `f` by `_stop_factor(...)` before the second solve.
- **Pinned** means joint i sits within `pin_tol` (0.02 rad) of a position limit and its bound is active in the first (scale 1) solve.
- **Responsible (`pin_probe`, the key idea):** re-solve the first QP with the pinned joints' position bounds opened to the velocity box. This is one extra 8-variable QP, run only while pinned and u > u_pin0. Then `resp = u - u_free`: the part of the unwanted/along ratio the pin causes.
  - j6_hold: u = 0.67, resp = 0.67.
  - Boot corner (boot_yaw): u = 0.5-0.75 but resp <= 0.26. That sideways motion comes from the coupling/singularity, not from the pin.
  - The first version measured reach loss of the Jacobian span instead (kept as `pin_probe=False`). It could not tell the two apart: boot_yaw fell to 0.486 (gate 0.60) and random_holdout_boot to 0.49.
- **Stop:** `f *= 1 - (1 - rho_stop) * smooth((resp - pin_r0)/(pin_r1 - pin_r0)) * smooth((u - u_pin0)/(u_pin1 - u_pin0))`, with `rho_stop` 1e-3, pin_r 0.30..0.45 and u_pin 0.50..0.65.
  - The slow-down reward vanishes, so the QP picks s -> 0 and stands still. Braking stays inside the acceleration box (qdd 20).
  - The stop is stable: once the arm stands still, u from the first solve no longer changes. It lets go as soon as the command changes.
  - A feasible second group still tracks: joint_limit_roll's "+z while rolling into the stop" segment gives 0.78 against 0.72 for the base.
- **Why u ~ 0.6 and not the report's "u > 1":** in j6_hold the creep has two phases.
  - Phase 1, J6 pinned: u = 0.67, 18-22 mm/s of translation for about 3.8 s.
  - Phase 2, J4 and J6 pinned: u = 1.0-1.5, 26 mm/s.
  - A threshold at u >= 0.7 stops only phase 2, and creep is 0.072 m (u_pin 0.7..0.85 and 0.9..1.1 both measured 0.072).

### Measured conflicts (cannot all be met)

**holdout.progress.** holdout.big_yaw (yaw about world z from READY) is j6_hold mirrored: same pose, J6- instead of J6+. The command axis is about a6, and the pinned-phase statistics match j6 to 2 digits (u, resp, along ratio 0.45-0.95, 18-22 mm/s translation). In both, the only along progress available with J6 pinned comes with that translation.

Trade-off curve (rho_stop at the default thresholds):

| rho_stop | j6_hold.creep_m (m) | big_yaw progress |
|---|---|---|
| 0.3 | 0.084 | 0.824 |
| 0.1 | 0.065 | 0.770 |
| 0.03 | 0.0100 | 0.747 |
| 0.01 | 0.0037 | 0.740 |
| 1e-3 | 0.0009 | 0.737 |

- With j6 <= 0.01, big_yaw <= ~0.747, so holdout <= ~0.771.
- holdout >= 0.78 needs big_yaw >= ~0.81 (given random_holdout_boot 0.594), which means a j6 creep of about 0.08 m.
- In the merge, a boot track that lifts random_holdout_boot by >= 0.07 above 0.594 recovers the holdout gate.

**trap.spec_traps 69 (base 8).** These are the stop working as designed; `trapstat.py` lists the cases.
- 59 of the 69 have label_strict BLOCKED_LIMIT: the 1st-order motion exists, but a joint limit is 1-2 cm away.
- 7 are RECONFIG_FAR and 2 are BLOCKED_WORKSPACE.
- 1 is the base's own strict trap (id 1175).
- 45 of the 69 stop at u >= 1, where even the report's "rho -> 0 once u > 1" would stop. The base reaches progress 0.15-0.5 in them only by creeping sideways (off 0.2-0.36).
- trap.off drops from 0.131 to 0.109.
- Re-running the 69 cases: u_pin 0.7..0.85 leaves 53 traps, and 0.9..1.1 leaves 43. Both are <= 60, but j6 is then 0.072.
- The two gates want opposite things. The default favours the stated target (j6 <= 0.01).
- I rejected two tricks:
  - A creep "budget" that resets on release: it ratchets by tapping, the flaw the report found in fwd_dynamics.
  - Pushing the residual into tilt so the tool translation looks clean: that bends at off/along ~1.2.

Other costs of the stop, all inherent (the base creeps there):
- joint_limit_roll 0.851 -> 0.778, random_joystick 0.819 -> 0.757, random_joystick_fast 0.859 -> 0.835.
- `stuck` goes up wherever it stops (visible .008 -> .045, sweep77 .017 -> .065).

Operating points for the merger:
- default `{}`: j6 pass, holdout / spec_traps fail.
- `{"u_pin0":0.7,"u_pin1":0.85}`: j6 0.072, big_yaw / joint_limit_roll back to base, est. 53 spec traps.

## #8: hygiene

- **Bad twist.** Any non-finite component, or any |component| > `twist_max` (50), is a release: a zero twist, so the reference resets and the solver brakes within amax. Tested with NaN, +inf, -inf and 1e6 mid-motion: qdd <= 20, internal state finite afterwards.
- **Non-finite q:** the solver continues from its own last output `q_last`. Open loop, that is the commanded pose. It treats the tick as a release, so it brakes instead of freezing in one tick (qdd 20). `reset()` with a NaN entry replaces it with 0 and clips.
- **Out-of-range q, in `_oor_guard`, called from `_bounds`:**
  - It replaces the one-tick snap `(limit - q)/dt`.
  - A joint outside its limit is never moved further out. It is driven back toward `limit - oor_margin` (5 mm) on a braking profile (`a_oor` 8 rad/s^2, `v_oor` 1 rad/s).
  - The final `np.clip` allows a joint to stay where it is while outside.
  - Tested on 24 cases: every joint, both sides, 0.05 and 0.3 rad out, with a command and released. All end inside, with |qd| <= vmax and qdd <= 20. The gate's oor_q0 passes.
- **Bounded state.** The old `self.info = dict(...)` is now `self.diag`, a fixed-size dict overwritten every tick. tracemalloc over 11k steps shows no growth (970 B, then 2964 B).
- **`info()` method.** Cheap: about 0.1 ms, computed on demand from the last tick. Keys:
  - `s_lin`, `s_ang`, `unwanted_ratio`, `swing_gate`, `swing_on`, `sigma_min`, `released`, `bad_twist`, `bad_q`.
  - `active_bounds` = [{joint (1-based), bound '+'/'-', kind: position|guard|velocity|accel|elbow|out of range}], and `active_ids` such as `['J6+:position']`.
  - `stopped_infeasible`, `pinned`, `pin_responsibility`.
  - `limiting`, a human-readable string: 'blocked: J6 at +limit', 'slowed: J2 at +limit', 'wrist straight: reconfiguring', 'elbow stretched', 'shoulder singularity', 'J3 outside +limit: recovering', 'invalid twist: treated as release', 'braking', 'idle', 'ok'.

## Hook points (for the merger)

1. `__init__` signature: a block of new params after `neo_*`. `__init__` body: a block of attribute assignments.
2. `reset()`:
   - `reshape(6)` plus a NaN guard.
   - `self.info = {}` is replaced by `self.diag = {}` and `self.q_last = q0.copy()`.
3. `_bounds()`: just before the hard URDF guard, `if self.hygiene: return self._oor_guard(q, lb2, ub2)`.
4. `step()`:
   - At the top: the per-tick reset of `_fstop/_pin/_resp/_qdp_in`, then `q, v, bad_tw = self._sanitize(q, v)`.
   - In the adapt block, after the u_pow line: `if self.stop_creep: f *= self._stop_factor(u, x, lb, ub, q, JW, wl, wa, (H, g, C, d, nl, na, ufun))`. The tuple is used to re-solve the probe QP: H and g before rho is added, C and d of the current tick.
   - Final clip: `np.clip(q + qd*dt, min(lower, q), max(upper, q))` when hygiene is on.
   - `self.info = dict(...)` is replaced by `self.diag = dict(..., q, qd, lb, ub, released, bad_twist)`, followed by `self._guard_state(qn, pe, R)`.
5. New methods: `_oor_guard`, `_pinned`, `_reach_loss`, `_free_probe`, `_stop_factor`, `_sanitize`, `_guard_state`, `_bound_kind`, `info`, `_limiting`.

Interaction warnings:
- **`self.info` vs `info()`.** The boot, wrist and elbow solvers all still assign `self.info = dict(...)` in step() and `self.info = {}` in reset(). This would shadow the `info()` method. In the merge, rename every one of them to `self.diag`. Extra keys (boot's `boot`, elbow's `sh`) are fine, because info() reads them with `.get`.
- **Second solve in the adapt block.** If another track re-solves after the adapt block (for example a no-backwards swing re-solve), it must reapply `f *= self._stop_factor(...)`, or the creep comes back on those ticks.
- **Pin detection** uses position limits only (`self.lo/self.hi`), not the elbow band. An elbow-track band therefore never triggers the stop.
- **The probe QP** reuses H and g, so it already contains the swing bias and damping of that tick. A track that adds QP rows changes `C`/`d`: the probe indexes d[i] / d[8+i] for joint i's lower/upper bound, so new rows must be appended after the 16 box rows.
- **The boot track** changes the motion at the folded corner. Responsibility keeps my stop off there today (resp <= 0.26), but re-check boot_yaw.progress after the merge.

## Files

- Tests and tools:
  - `test_hyg.py`: NaN, inf, out-of-range, bounded memory, timing.
  - `probe.py`, `sel.py`: quick scenario metrics.
  - `trace_u.py`, `trace_pj.py`: where progress comes from at pinned ticks.
  - `j6u.py`: u/resp timeline.
  - `subsp.py`: zero-translation alternative.
  - `segcmp.py`: per-segment comparison.
  - `trapcase.py`, `trapstat.py`, `trapcount.py`: trap cases.
- Gate outputs: `g_base.txt`, `g_cur.txt` (the interrupted attempt), `g_nostop.txt`, `g_v3.txt`, `g_quick_final.txt`/`quick.json`, `g_full_final.txt`/`full.json`.
- `solver_v1.py` / `solver_v2_start.py`: earlier states (reach-loss responsibility).
