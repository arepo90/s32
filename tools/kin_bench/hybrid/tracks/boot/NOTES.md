# Track: boot-corner unfold (report graft #7) on qp_dik

Solver: `hybrid/boot/solver.py`, diff vs base: `hybrid/boot/graft.diff` (base = `cands/qp_dik/solver.py`).
Flag `boot_unfold=True` (default ON). With `boot_unfold=False` the solver reproduces the base exactly
(bu_lvl stays 0, so the u-relaxation divides by 1).

## Diagnosis (random_holdout_boot, seed 99, 30 s from q=0)
`trace_boot.py` gives per-segment traces (`tr_off.txt` for the base, `tr_on.txt` for the graft).
- Base, 0.536: the arm never leaves the stowed corner. J2 is pinned at 0 (upper limit), and J3 is at or near 0
  (lower limit, folded elbow). Segments 6, 7, 12, 15, 16, 22 and 23 stall with s_lin 0.34-0.6 and bound
  rows 2 (J3 lo) and 9 (J2 hi) active. Most loss is in seg 7 (+x with pitch, s_l 0.38, s_a 0.44, lost 0.33),
  seg 15 (lost 0.28), seg 12 (0.18) and seg 23 (0.16).
- The QP is exact and 6-DOF, so it has no null space to spend. Every translation that would unfold J2
  first needs J2 to move *against* its current first-order contribution. The QP takes the local optimum
  and stays in the corner.
- With the graft: seg 6 (-z, s_l 0.38) is still lost (prog -0.02, and it was 0.01 in the base). There the
  unfold drives J2 to -0.34 at 0.57 rad/s. From seg 7 on the arm has left the corner (J2 -0.68 at seg 9),
  and segs 8-23 run at 0.85-1.0. All of the gain comes from *leaving the corner early and staying out*,
  not from better tracking inside it.

## Mechanism (`_unfold_terms`, 3 hooks in `step`)
- Corner proximity: `c2 = 1-smooth((hi2-q2)/bu_band)` and `c3 = 1-smooth((q3-lo3)/bu_band)`, with bu_band 0.5 rad.
- Stall signal (previous tick): `s = min(s_l, 1 - bu_ang*(1-s_a))` over the commanded groups. The stall is
  full at s <= bu_s_on (0.5) and fades out by 0.8.
- Level = max(c2, c3) * stall, rate-limited (rise 0.1 s, fall 0.5 s), and reset to 0 on release, so the
  zero-twist brake and hold are untouched.
- Posture cost `0.5 w (qd_j - r_j)^2` on J2/J3 only, with w = bu_w(0.1) * level * fa_j:
  - r_j = bu_k*(target - q_j), capped at bu_v = 0.6 rad/s (vmax is 1.5). The target is 0.8 rad off the
    stowed limit, J2 down and J3 up.
  - fa_j = smooth((cos_j - bu_cmin)/bu_cw), where cos_j is the weighted cosine between the unfold
    column J[:,j]*sign(r_j) and the command. bu_cmin = -0.2 and bu_cw = 0.3, so the pull is reduced only
    when the column is clearly against the stick.
- Hook 2: in the corner, the adaptive unwanted-ratio shrink is relaxed: `u /= 1 + bu_relax*level`, with
  bu_relax 3. This is the permissive SNS-like part: the unfold may produce some sideways motion. Without
  it the shrink suppresses the escape (c4/c5: +0.01-0.03).
- The cost is a 6x6 diagonal add plus one dot product per joint. step() timing is unchanged
  (trap ms_p99 1.40 ms on and 1.41 ms off).

## What changed this session (vs the interrupted attempt)
`bu_ang` is new, and its default is 0.5. In the interrupted attempt (equivalent to bu_ang = 1) a pure
rotation command with s_a ~0.6 triggered the unfold. That was a J2/J3 pull for a rotate-only stick,
which made boot_yaw translate 0.0876 m instead of the base 0.0775 m. At 0.5:
- boot_yaw is identical to the base: translation 0.0775 and progress 0.6084. The wrist track is trying to
  bring this translation under 0.02, and this setting means the graft no longer adds to it.
- Dev seeds 1-8 (random 30 s from q=0): 0.770/0.199 -> 0.780/0.178 (progress/off).
- Fresh seeds 9-16: 0.841/0.151 -> 0.848/0.138. The base on those seeds is 0.839/0.135.
- Seed 99: 0.775 -> 0.767.

## Results (final defaults)
Quick gates (`g_final_quick.txt`) and full gates (`gfull.txt`, `full.json`), against the base:
| gate | base | boot |
|---|---|---|
| boot_random.progress (>=0.75) | 0.536 FAIL | **0.767 PASS** |
| visible.boot_zero | 0.985 | 0.985 |
| boot_yaw.progress (>=0.6) | 0.608 | 0.608 |
| boot_yaw.translation_m | 0.0775 | 0.0775 (unchanged; fixing it is not this track's job) |
| holdout.progress | 0.784 | 0.817 |
| holdout.off | 0.139 | 0.135 |
| visible.progress | 0.8955 | 0.895 (random_joystick 0.819 -> 0.814) |
| visible.off | 0.0774 | 0.0779 |
| push_inward.min / chatter / zero_stop.stop_qdd | 0.922 / 0.793 / 20 | same |
| sweep77.progress / off | 0.824 / 0.146 | 0.825 / 0.148 |
| trap.spec_traps (<=60) | 8 | 10 |
| trap.strict_traps (==0) | 1 (case 1175) | 1 (same case 1175, already failing in the base) |
| trap.progress / off | 0.798 / 0.131 | 0.801 / 0.139 |
| violations everywhere | 0 | 0 |

The gates this track does not own still fail exactly as in the base: fine.*, j6_hold, oor_q0,
shoulder_wrist and boot_yaw.translation.
gates.py prints "REGRESS" on `holdout.random_holdout_boot` because that key contains no
higher-is-better token. It went 0.536 -> 0.767, which is an improvement.

Trap per-case diff (`trap_on.json` vs `trap_off.json`): there are 3 new spec traps, all at configurations in
the corner band, and one trap was fixed (1909, sing_folded -x, 0.13 -> 0.34). Five cases gained more than 0.2 and two lost more than 0.2.
- 289 (-x, J2 runs into 0): 0.30 -> 0.03.
- 1103 (-z, J3 = 0, J5 near its limit): 0.18 -> 0.13.
- 1593 (-pitch, wrist singular, J3 = 0.19): 0.23 -> 0.11.

These are the price of the strategic pull. Over 1 s, unfolding against or orthogonal to the stick looks
like a stall. Over 30 s it is what gets the arm out of the corner.

## Tried and rejected (numbers: s99 / dev1-8 progress/off)
- Joint-space along-command test (damped-LS share of the joint instead of the column cosine):
  0.671 / 0.742. This kills the seed-99 gain, because the useful unfold is *not* along the stick in joint space.
- Stricter cosine, bu_cmin 0.0 / 0.1: s99 0.733 / 0.681.
- Escalating cosine (strict 0.1 at first, then relax to -0.2 over bu_esc of sustained stall): fixes all three
  new traps (289 -> 0.40, 1103 -> 0.17, 1593 -> 0.18) but s99 falls to 0.750-0.757 (esc 0.25-0.5).
  I rejected it to keep margin on the gate. If a merged build has spare boot margin, it is a clean
  follow-up: about 8 lines in `_unfold_terms` plus a `bu_age` state.
- bu_ang 0: s99 0.761, dev 0.776/0.175. Also rules out 1593, but leaves less margin.
- bu_ang 0.7 or 1.0: seed 3 flips 0.81 -> 0.70 and boot_yaw translation gets worse.
- bu_w 0.3-1.0 without the relax: 0.68. bu_cmin -1.1 (no direction filter): 0.67. bu_s_on 0.3: 0.68.
  The posture cost alone is not enough. The u-relaxation (hook 2) and s_on 0.5 are both needed.
- The null_escape SNS fallback was not needed: the posture cost plus the relaxation reaches 0.767.

## Hook points for the merger (all marked `graft #7`)
1. `__init__` signature: 15 `bu_*` params plus `boot_unfold`; the attribute block follows them.
2. `reset`: `self.bu_lvl, self.bu_sprev = 0.0, 1.0`.
3. New method `_unfold_terms(q, J, v, released)` (self-contained). It uses `self.hi/self.lo/self.Wm/_smooth`.
4. `step`, hook 1/3: after `nl, na` are computed and before `def solve`, add the diagonal to H[:6,:6] and the
   vector to g[:6]. It sets the local `bu_lvl`.
5. `step`, hook 2/3: inside `if self.adapt and not released`, right after `u = self._unwanted_ratio(...)`:
   `u /= 1.0 + self.bu_relax * bu_lvl`.
6. `step`, hook 3/3: after `s_l, s_a = x[6], x[7]`, set `self.bu_sprev`.
7. `info['boot'] = bu_lvl`.

Interactions:
- wrist / boot_yaw: the unfold is inactive in boot_yaw (s_l = 1 and s_a >= 0.58, so stall < 0.5 after
  bu_ang). If the wrist track lowers s_a near q=0 (for example by restricting J4/J6 whip), the stall can
  rise and J2/J3 will be pulled. Check boot_yaw.translation after merging. Raising bu_ang raises that risk.
- elbow: any elbow keep-out or q3* graft near the *folded* side (J3 ~ 0) shares the corner. The J3 unfold
  target is 0.8 rad (q3 = 0.8), far from q3* = 2.97, so they do not conflict, unless the elbow track adds
  a folded-side keep-out above 0.8.
- hygiene / oor_q0: the graft reads `self.hi/self.lo` and q as given. A q clamp added in step before
  `_unfold_terms` is fine.
- If another track changes the slack variables or the meaning of `act`/`s_l`/`s_a`, hook 3/3 must still
  feed the commanded-group slack scale from the previous tick.
- The u-relaxation multiplies the adaptive shrink. If a track replaces `_unwanted_ratio` or the shrink
  law, keep the division (or an equivalent) or boot_random drops by about 0.02-0.03.

## Scripts in this dir
- `trace_boot.py`: per-segment or per-tick trace.
- `bootdev.py`: seed 99 plus dev seeds from q=0.
- `corner.py`: random starts in the corner.
- `s99.py`: one-at-a-time parameter sweeps.
- `yaw.py`: boot_yaw trace.
- `case.py`: tick trace of a trapfind case.
- `trapsub.py`: the 889 band trap cases.
- `quick.py`: boot metrics only.
- Outputs: `*.txt`, `trap_on.json`, `trap_off.json`.
