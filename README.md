# s32: dicerox 6-DOF arm control (workspace overview and handover)

This is the entry point for anyone, human or agent, taking over this workspace.
It covers:
- what exists and how to run it;
- how the system is put together and why it was built that way;
- what is still open, and how the firmware side is planned.

Last updated: 2026-11-30.

---

## 1. Status at a glance

| Area | State |
|---|---|
| `src/arm_description` | Done. Full robot URDF (arm + tracked chassis + 4 flippers). Self-contained: the arm meshes were copied in, so the old `arm_teleop` package is no longer needed |
| `src/arm_servo` | **Working.** Moves the end effector from a joystick or keyboard, shows it in RViz, and publishes `/joint_states` at 100 Hz. End-to-end tested |
| Kinematics solver | Default: **`qp_hybrid`**, which is `qp_dik` (constrained-QP differential IK, the verified winner of a 7-way benchmark) plus 8 targeted fixes, adversarially verified. It passes every release gate except three that conflict with each other (§6.4). `solver:=qp_dik` gets the un-grafted core back |
| Xbox controller | Supported (`input:=joy`), not yet tested on a real pad. The keyboard emulator publishes the identical `/joy` layout |
| Firmware / real motors | Not started in this workspace. Bare-metal S32K344 + CAN sketches exist in `reference/` (§8) |
| Ethernet PC ↔ S32K344 | **Working** (`reference/s32k344_eth`): UDP port 5000 both ways, board 192.168.100.2, laptop 192.168.100.1 (profile `s32-board`). See `reference/README.md` "Ethernet link" |
| Collision avoidance | Not in this workspace yet. The old FCL code lives in `~/RoboCorea` (§10) |

`~/s32` is a git repository, pushed to **https://github.com/arepo90/s32** (public, branch `main`).
colcon output (`build/`, `install/`, `log/`), firmware `build/` folders and Python caches are git-ignored.

---

## 2. Layout

```
s32/
├── README.md                ← this file
├── src/
│   ├── arm_description/     URDF + meshes (robot model)
│   └── arm_servo/           the servo package (ament_python)
│       ├── arm_servo/
│       │   ├── servo_node.py      100 Hz loop: /joy → solver → /joint_states
│       │   ├── kinematics.py      numpy FK/Jacobian traced from the URDF string
│       │   ├── joy_mapping.py     Xbox /joy → unit Cartesian command
│       │   ├── stuck_monitor.py   explains "stick held but the arm won't move"
│       │   ├── keyboard_joy.py    Tk window: held keys → /joy (Xbox layout)
│       │   ├── zero_joints.py     publishes the 4 flipper joints at 0 (so RViz shows the chassis)
│       │   └── solvers/           pluggable differential-IK solvers (one contract)
│       ├── config/servo.yaml      every tunable (speeds, ramps, poses, solver choice)
│       ├── launch/servo.launch.py
│       ├── rviz/servo.rviz
│       ├── docs/kinematics_options.md   the full solver decision report (numbers + reasoning)
│       └── README.md              package-level usage and controls
├── tools/kin_bench/         offline benchmark, gates, trap finder, all candidate solvers, hybrid build (§7)
├── tools/e2e/               end-to-end test of the running servo: e2e_run.sh [solver]
├── reference/               S32K344 + ESP32 firmware sketches and hardware notes (§8)
├── build/ install/ log/     colcon output (generated)
```

---

## 3. Quick start

```bash
cd ~/s32
source /opt/ros/humble/setup.bash        # ALWAYS before building, or install/setup.bash won't chain ROS
colcon build --symlink-install --packages-select arm_description arm_servo
source install/setup.bash
ros2 launch arm_servo servo.launch.py                    # RViz + keyboard window
ros2 launch arm_servo servo.launch.py input:=joy         # Xbox pad via joy_node
ros2 launch arm_servo servo.launch.py solver:=dls_tuned rviz:=false flippers:=false
tools/e2e/e2e_run.sh [solver]                            # end-to-end test (isolated domain 77, no RViz), prints RESULT: PASS/FAIL
```

**Keyboard** (the window must have focus; a key moves only while held, and releasing everything is a centred stick):

| Keys | Action |
|---|---|
| W/S | forward/back (world x) |
| A/D | left/right (world y) |
| R/F | up/down (world z) |
| Q/E | yaw |
| I/K | pitch up/down |
| J/L | roll |
| Shift (hold) | fine mode: 30% stick |
| Space (hold) | freeze |
| X | cycle speed 100/50/25% |
| T | rotate about world ↔ tool axes |
| G | go to the ready pose |
| H | go home (stow, q = 0) |

**Xbox:**

| Control | Action |
|---|---|
| Left stick | x/y |
| Right stick Y | z |
| Right stick X | yaw |
| LT/RT | pitch |
| LB/RB | roll |
| X | speed |
| Y | world/tool rotation |
| Start | ready pose |
| Back | home |
| Guide (hold) | freeze |

Useful while running:

```bash
ros2 topic echo /joint_states                 # the firmware-facing output
ros2 topic echo /servo_node/status            # JSON: mode, solver, speed, sigma_min, stuck reason, solver's 'limiting', EE xyz, q
ros2 service call /servo_node/go_ready std_srvs/srv/Trigger "{}"
```

**Environment quirks on this machine:**
- **RMW:** the machine uses `RMW_IMPLEMENTATION=rmw_zenoh_cpp`, with a router (`rmw_zenohd`) running. Tests here used `ROS_DOMAIN_ID=77` to stay isolated.
- **CPU:** the machine has 16 cores and is often loaded by other work. Run heavy offline tools with `nice -n 19 env OMP_NUM_THREADS=1`.
- **Serial ports:** `/dev/ttyACM0` is shared. It belongs to the S32K344 console when that board is plugged in, but another project (the "brazo" hand's Teensy) also uses `ttyACM0`. Always check `ls /dev/ttyACM*` and ask before touching a port.

---

## 4. System architecture

### 4.1 Today (simulation / digital twin)

```
 keyboard_joy (Tk) ─┐
                    ├─► /joy (sensor_msgs/Joy, Xbox layout)
 joy_node (Xbox) ───┘          │
                               ▼
                 ┌─────────────────────────── servo_node (100 Hz) ───────────────────────────┐
                 │ joy_mapping → unit cmd (world frame)                                      │
                 │  → scale (0.15 m/s, 0.5 rad/s) → ramp (1.5 m/s², 5 rad/s²)                │
                 │  → [tool-frame rotation option] → world→base_link                         │
                 │  → solver.step(q, twist)            (arm_servo/solvers/<name>.py)         │
                 │  → safety net: finite check, |qd| ≤ 1.5 rad/s clamp, URDF limit clamp     │
                 │  → stuck_monitor (diagnoses blocked commands)                             │
                 │ pose moves (G/H, Start/Back): min-jerk joint interpolation                │
                 └───────────────┬───────────────────────────────────────────────────────────┘
                                 ▼
             /joint_states (Joint1..Joint6, rad, + velocity)  ◄── zero_joints (Flipper1J..4J = 0)
                                 │
                 robot_state_publisher (URDF) → /tf → RViz
```

### 4.2 Target (with hardware), proposed in §8

```
 servo_node ─► /joint_states ─► arm_bridge (new ROS node, PC) ─USB serial─► S32K344 firmware ─CAN 500k─► J1..J6 actuators
                    ▲                                                            │
                    └──────── /joint_states_measured  ◄── encoder feedback ◄─────┘
```

### 4.3 Interfaces and conventions

- **`/joint_states`** (output for the firmware): names `Joint1..Joint6`, position in **rad**, URDF convention, velocity filled in. It is the integrated *command*, not a measurement (§5.1).
- **Frames:**
  - `world_link` is z-up and is the frame the operator commands in.
  - `base_link` is mounted **upside down** under it (rpy = [π, 0, 0]), so base +z points down.
  - The tool frame is `Link6`. The approach direction is Link6 **−z**, because Link6 +z points back toward the wrist.
- **Joint limits (URDF, rad):**
  - J1 ±1.5708
  - J2 [−π, 0]
  - J3 [0, 3.49066]
  - J4, J5, J6 ±1.5708
  - The servo also caps every joint at 1.5 rad/s.
- **q = 0 is the stowed boot pose:**
  - The upper arm points backwards and the forearm is folded onto it.
  - The firmware zeroes its encoders at enable, so the arm must be powered in that pose (§8.4).
  - q = 0 is **exactly singular**: the wrist is straight (J5 = 0), and J2/J3 sit on their limits.
- **Solver contract** (shared by the package and the offline benchmark, so solvers drop in unchanged):

  ```python
  make_solver(kin, dt, **params) -> solver
  solver.reset(q0)                   # re-seed internal state
  solver.step(q, twist_base) -> q_next   # q = previous command; twist = [v; w] of Link6 in base_link
  ```

  `kin` is `arm_servo.kinematics.ArmKin`. It is API-identical to the benchmark's `kin.py`; FK and Jacobian were verified bit-identical.

---

## 5. Design decisions and the reasoning behind them

### 5.1 Open-loop command integration
`q` is the integrated command, seeded from `initial_positions` (default 0, the firmware's boot pose).
- **Why:** the old firmware path was position-command only, and arm telemetry was too slow to close the loop on.
- **Consequence:** if the real motors lag the command (see the speed mismatch in §8.5), the published `q` and the real arm diverge.
- **Plan:** feed measured encoder positions back later. The QP solver structure supports re-seeding with `reset(q_measured)`.

### 5.2 The node owns safety, not the solver
Every tick the node does these checks, whatever solver is loaded:
- rejects non-finite output;
- clamps each joint step to `max_joint_speed`;
- clamps to the URDF limits;
- catches solver exceptions and holds position.

**Why:** solvers are swappable research code, and the stream to the motors must never carry a NaN, a jump, or a limit violation.

### 5.3 Commands are ramped, and release brakes through the solver
- **Ramp:** stick and key inputs are step functions, so the node ramps them at 1.5 m/s² and 5 rad/s². The offline benchmark uses the same ramp, so its numbers transfer.
- **Release:** the node keeps stepping the solver with a zero twist for up to 0.5 s, so the solver can decelerate inside its acceleration limits. Only then does it hold exactly and reset the solver.
- **Why braking matters:** a one-tick stop is a velocity step on real motors. Verifiers measured 59–147 rad/s² for one-tick stops.

### 5.4 Commands are in world frame; rotations optionally in tool frame
Translation is always in z-up `world_link`, which is intuitive for an operator standing by the robot. Rotation can be about world axes or about Link6's axes (T key / Y button).

### 5.5 The keyboard emulates the Xbox `/joy` message
The keyboard does not get its own command path, so everything tested with the keyboard exercises the exact code the controller will use.
- X11 auto-repeat (release+press pairs) is debounced with a 40 ms delay.
- Losing window focus releases all keys, which is a safety measure.

### 5.6 Flipper joints come from a separate node
`zero_joints` publishes `Flipper1J..4J = 0` so robot_state_publisher can place the chassis. The servo's `/joint_states` then carries only the arm joints the firmware consumes. Disable it with `flippers:=false` once a real flipper publisher exists; the old `~/RoboCorea` system had `flipper_state`.

### 5.7 The stuck monitor tells the operator *why* the arm won't move
If the stick is held and progress stays under 20% for 0.4 s, the node runs a bounded-least-squares feasibility check and logs one warning per episode. It also puts the reason in the status JSON. Possible messages:
- `blocked by joint limit - Joint3 at upper limit (+200 deg)`: legitimate; no solver can do better.
- `lost direction - wrist straight (Joint5 ~ 0) ...`: a singularity; move another way first.
- `solver trap - a clean motion exists ... q=[...]`: a solver bug; report it with the printed q.

If the solver has an `info()` method (`qp_hybrid` does), its own one-line reason is appended, e.g. `(solver: blocked: J5 at -limit)`, and published as `limiting` in the status JSON.

**Why:** the user hit poses the arm "wouldn't get out of", and needed a way to tell joint limits from solver bugs.

### 5.8 Python first
Everything is numpy/scipy (already installed; no pip installs).
- Step p99 on an idle machine: `qp_dik` about 0.7 ms, `qp_hybrid` about 1.1 ms (max 1.5 ms). Under heavy parallel load it can reach 4–12 ms.
- A C++ port (Eigen + eiquadprog, est. 3–4 days, < 50 µs/tick) is recommended before hardware if the PC is loaded.

---

## 6. Kinematics: why singularities kept biting, and what was chosen

### 6.1 The arm
- **Spherical wrist:** the J4/J5/J6 axes meet at the J5 origin (< 1 µm residual).
- **Lengths:** J4→J5 is 0.345 m along the J4 axis; the wrist centre is 0.189 m from Link6 along the J6 axis; the upper arm is about 0.374 m.
- **Offsets:** a 3° tilt on Joint2, plus a 3.7° yaw and 24 mm offset on Joint3. Because of these, the position IK is "closed form + polish", not textbook.

There are three singularity families. About 39% of uniformly sampled joint space has weighted σ_min < 0.03.

1. **Wrist (J5 = 0):** J4 ∥ J6, so rotation about a4×a5 is lost. Recovery means swinging J4 by up to 90° (about 1 s) while J6 counter-rotates. The ±90° wrist limits rule out the usual 180° wrist flip, and a J4 swing in the wrong direction dead-ends at a limit.
2. **Elbow:** fully stretched at q3* ≈ 2.97289, which is the workspace boundary, and folded near q3 = 0. There is a trap: creeping past q3* onto the far branch, after which "inward" drives J3 into its 3.49 limit.
3. **Shoulder:** the wrist centre on the J1 axis. A lateral command there needs unbounded J1 speed.

### 6.2 Why it can't be "solved away"
The arm is 6 DOF with a 6-D task, so it has no redundancy. At a singular q, the lost twist component cannot be produced by any joint velocity. A solver can only choose what to do with that component:
- **bend:** substitute a nearby achievable direction, which is what DLS/SDLS do and shows up as sideways motion;
- **stop:** which is MoveIt's freeze;
- **reconfigure:** null motion first, then track.

The right policy is: per lost direction, slow down or reconfigure, never bend; and pick the reconfiguration branch non-locally.

### 6.3 The evidence (7 candidate solvers + baselines, benchmarked on this URDF)
- **Process:** each approach was built by an independent agent and tuned on visible scenarios. Then a separate skeptic verified it on a hidden holdout set, a random-start sweep, and adversarial probes. Three judges ranked the results under different lenses.
- **Numbers:** holdout progress / sideways / stuck, where ideal is 1 / 0 / 0.

| Approach | Holdout | Verdict |
|---|---|---|
| MoveIt 2 Servo (Humble; Jazzy uses the same logic) | 0.25 / 0.00 / **0.74** | Freezes; q = 0 has an infinite condition number, so it starts frozen. Ruled out |
| User's old SDLS (`~/RoboCorea/.../arm_teleop/sdls_servo.py`) | 0.73 / 0.28 / 0.09 | SDLS itself is fine. Its per-joint clip without a re-solve, plus the CLIK leash, cause the swerves, and it jumps 0.1 rad at power-on |
| Tuned DLS | 0.69 / 0.24 / 0.01 | Bends near singularities; after a long outward push it parks J3 at its limit |
| **qp_dik** (winner) | **0.78** / 0.14 / **0.02** | The only candidate with no permanent freeze, and zero violations in a 24k-step fuzz |
| fwd_dynamics (FZI-style) | 0.76 / 0.17 / 0.02 | Runner-up; mathematically DLS plus momentum |
| null_escape | 0.70 / 0.08 / 0.23 | Best out of the q = 0 corner, but freezes under gentle input. Was the interim default; likely cause of the user's "stuck" reports |
| nlp_pose / decoupled_wrist / analytic_ik | 0.62–0.69 | Each has a permanent freeze or a wrist whip. Used as parts donors |

An off-the-shelf survey (KDL WDLS, pink/mink, Drake DiffIK, FZI cartesian_controllers) found nothing that reconfigures toward a lost direction. See `src/arm_servo/docs/kinematics_options.md` for the full report.

### 6.4 The hybrid: `qp_hybrid` (the default)
The base is `qp_dik`. Each tick it solves an 8-variable QP over `[qd, s_lin, s_ang]`:
- **Cost:** weighted tracking error plus a penalty for slowing down. The `s` scales let translation or rotation slow down along their own direction instead of bending.
- **Hard bounds:** a braking damper at each joint limit, the velocity cap, a 20 rad/s² acceleration box, and a one-sided elbow keep-out band.
- **Solver:** an exact in-file Goldfarb-Idnani QP solver.

Eight grafts fix its verified defects:

| # | Graft | Fixes |
|---|---|---|
| 1 | Wrist swing rate proportional to the lost demand | The wrist whipped at 1.45 rad/s for tiny sticks, 144 rad of joint travel per metre of tool motion |
| 2 | Non-local, limit-aware J4 branch choice | Avoids the wrong-way J4 dead end at the wrist singularity |
| 3 | Exact arm/wrist coupling | A J4/J6 swing no longer translates the tool; boot yaw moved it 7.8 cm |
| 4 | Elbow branch safety and an escape probe | Covers exact stretch and the exact shoulder axis |
| 5 | Boot-corner unfold | Random driving from q = 0 reached only 0.54 progress |
| 6 | Stop instead of creeping at a pinned joint | The tool crept 12 cm while a roll was held into the J6 stop |
| 7 | NaN and out-of-range-q hygiene | Bad inputs no longer poison the solver state |
| 8 | `info()` diagnostics | Exposes what is limiting the motion |

**How it was built (2026-11-30 to 12-01):**
- Four graft tracks ran in parallel on copies of `qp_dik`, then were merged.
- Three adversarial verifiers (operator feel, hardware safety, trap hunting) tested the merge against a faithful emulation of `servo_node._tick`: ramp, settle, hold and reset. They found 14 major problems the gates could not see, for example a 50 Hz stop/go buzz at a pinned joint, J3 jolts up to 126 rad/s² and an elbow flip onto the far branch after a hold/reset.
- A fix round closed 12 of them and mostly closed one (unwanted motion in the stowed corner). The remaining one, more frequent stops, is the intended behaviour of graft 6.
- Every graft and fix sits behind a `make_solver` flag. `tools/kin_bench/hybrid/final/NOTES.md` lists every flag and tunable, with the per-finding numbers.

**Result** (`gates.py --full`, re-run independently on the adopted file):

| Gate | qp_dik | qp_hybrid | Threshold |
|---|---|---|---|
| fine.whip_max (rad of joint travel per m of tool motion) | 143.8 FAIL | **12.5** | ≤ 15 |
| j6_hold.creep_m (tool creep, roll held into the J6 stop) | 0.123 FAIL | **0.007** | ≤ 0.01 |
| oor_q0 (start with J3 past its limit) | FAIL (2 rad one-tick snap) | **pass** | pass |
| shoulder_wrist.progress | 0.24 FAIL | **0.82** | ≥ 0.5 |
| boot_random.progress (one seed) | 0.54 FAIL | **0.76** | ≥ 0.75 |
| trap.strict_traps / spec_traps | 1 FAIL / 8 | **0** / 13 | 0 / ≤ 60 |
| visible.progress | 0.896 | 0.891 | ≥ 0.88 |
| sweep77.progress | 0.824 | 0.820 | ≥ 0.80 |
| holdout.progress | 0.784 | 0.757 **FAIL** | ≥ 0.78 |
| fine.progress_min | 0.24 FAIL | 0.22 **FAIL** | ≥ 0.70 |
| boot_yaw.translation_m | 0.077 FAIL | 0.078 **FAIL** | ≤ 0.02 |
| violations / stop_qdd | 0 / 20 | 0 / 20 | 0 / ≤ 25 |

All 13 spec traps are labelled "blocked by a limit or the workspace" by the strict oracle: they are legitimate stops, not freezes. The boot_random gate scores a single seed. Over 50 fresh boot seeds the two solvers are close (0.813 vs 0.805).

**The three remaining FAILs conflict with other gates; they are not bugs:**
- **holdout:**
  - `slow_fine` scores 0.934 on qp_dik only because of the 144 rad/m whip.
  - `big_yaw` is `j6_hold` mirrored, so its progress needs the creep that `j6_hold` forbids.
  - With both the whip and the creep fixed, the best holdout found was about 0.76.
- **fine.progress_min:** at J5 = 0.02, rotating about the lost axis needs more than 100 rad/m of J4/J6 swing, which the whip gate forbids. The hybrid waits about 1.5 s, then swings at a rate proportional to the stick.
- **boot_yaw translation:** at q = 0, yaw *is* the lost wrist axis. Only J1 and J5 can yaw, and the wrist centre is 2.8 cm off the J1 axis, so pure yaw moves the tool several cm unless J2/J3 unfold first.

**What an operator notices compared with qp_dik:**
- **It stops instead of sliding sideways when a joint is pinned at a limit.** In random 60 s sessions, freezes longer than 1 s happen 0.6–0.8 times per session, against 0.15–0.34 for qp_dik. The warning and the status `limiting` field name the joint, e.g. `blocked: J5 at -limit`; command another direction to get out. No threshold was found that separates these stops from the J6-stop creep the gate forbids.
- **Small-stick rotation near a straight wrist:** within about 0.1 rad of J5 = 0, a small rotation stick barely moves for about 1.5 s, then the wrist swings. Bigger sticks, or bending J5 first, avoid the wait.
- **No fast J4/J6 whip on small sticks.** Out-of-range or NaN input brakes instead of snapping. The elbow never flips onto the far branch.

**Gate-suite follow-ups the verifiers recommended:**
- Re-derive `fine.whip_max` per direction.
- Score boot_random over 20 or more seeds.
- Add a node-style hold+reset step to the episodes.
- Add a chatter metric (alternating-qdd runs) and an off-axis metric for boot-corner starts.

**Hardware ceiling, regardless of solver:** rotating about the lost wrist axis costs about 1 s of reconfiguration, and every approach tops out around 0.82 there. With a joint pinned at a limit, some directions are truly impossible; the stuck monitor says when.

---

## 7. Offline benchmark and tools (`tools/kin_bench/`)

These tools are copied out of the session scratchpad so they survive.

| Path | What |
|---|---|
| `bench/kin.py` | Reference FK/Jacobian, same as the package's |
| `bench/run.py <solver>` | 11 visible scenarios aimed at each singularity and limit, scored only from FK of the solver's actual output |
| `bench/sweep.py <solver>` | Random-start robustness sweep |
| `holdout/holdout_scenarios.py` | 7 hidden scenarios, used to catch overfitting (`run.py --scenario-file`) |
| `hybrid/gates.py <solver> [--full]` | The release gates: visible, holdout, push-duration, fine-stick whip, J6-stop creep, boot yaw, shoulder+wrist, unramped stop, NaN, out-of-range q0. `--full` adds sweep77 and trapfind |
| `trap/trapfind.py <solver>` | 2880 (pose, command) cases with a feasibility oracle. Labels each case FEASIBLE / RECONFIG / BLOCKED_LIMIT / BLOCKED_WORKSPACE and counts true solver traps |
| `cands/<name>/` | Every candidate solver plus NOTES.md (method, tunables, failure analysis) |
| `hybrid/final/` | The adopted `qp_hybrid` source (`solver.py`, identical to the package's apart from a header line), `NOTES.md` (every flag, tunable and verifier finding), its gate card and trapfind results |
| `hybrid/tracks/`, `hybrid/merged/`, `hybrid/verify/` | The four graft tracks, the merge, and the three verifiers' repro scripts (operator, hardware, traps) |
| `../e2e/e2e_run.sh [solver]` | End-to-end test of the launched node over ROS: start pose, direction of every stick, hold-still, 100 Hz, limits, Start/Back, joy timeout |
| `report/kinematics_options.md` | The decision report |

Metrics:
- **progress:** achieved motion along the command ÷ commanded; 1 is perfect.
- **off:** unwanted motion ÷ commanded; 0 is perfect.
- **stuck:** fraction of ticks with progress < 0.1.
- **whip:** joint travel per metre of tool motion.
- Velocity, acceleration and limit violations must be 0.

---

## 8. Firmware side (planned, not built here)

### 8.1 Hardware (from `reference/README.md` and `~/RoboCorea/firmware/ESP/include/config.h`)

The arm runs on one mixed CAN bus at 500 kbit/s with 11-bit IDs.

| Joint | Actuator | Protocol / ID | Gearing | Sign used by RoboCorea |
|---|---|---|---|---|
| J1–J3 | Steadywin GIM8108-48-D, clone ODrive v3.x (fw 0.5.14), 24 V | ODrive CANSimple, nodes 0x10/0x11/0x12 (`ID = node<<5 \| cmd`) | 48:1; **units are motor turns**, so 48 turns = 360° at the output | `motor_turns = zero − (deg/360)·48` (dir −1) |
| J4 | ZE300 | request `0x100\|13`, reply 13 | 1:8 inside the driver, commanded in output degrees (16384 counts/rev) | +1, to re-verify |
| J5–J6 | LKTech / MyActuator | `0x140 + 14/15` | 10:1 | +1, to re-verify |

Notes from the reference README:
- The ODrive's own `gear_ratio` field says 8 and is wrong; use 48.
- The factory limits are dangerous: 40 A and 20 turns/s. Firmware must send its own limits before enabling.

### 8.2 Board and existing sketches (`reference/`)
The new real-time controller is an NXP **FRDM-A-S32K344** (Cortex-M7), programmed bare-metal with CMake + arm-none-eabi-gcc. It has no SDK, and it is flashed through S32DS's P&E `pegdbserver_console`. **Read `reference/README.md` before touching the board.** It lists every gotcha that already cost time: the boot header, ECC RAM init, FlexCAN RAM zeroing, clock gating, no libc, and the TJA1043 enable pins.

| Project | Status |
|---|---|
| `s32k344_blink`, `_uart`, `_can` | Board bring-up |
| `s32k344_odrive` | Listen-only CAN decoder for heartbeats and encoders |
| `s32k344_odrive_pos` | Scripted position moves |
| **`s32k344_odrive_ctl`** | **The starting point.** A USB-serial text ↔ CAN bridge for one ODrive joint: `enable`, `pos`, `traj`, `range`, `idle`, `status`. It has firmware-side safety: a keepalive (releases after 3 s of silence), idle on axis error, lost heartbeat or unacknowledged frames, and its own trajectory limits. `scripts/motor.py` is the PC side, in output degrees |
| `s32k344_eth` | Ethernet (EMAC + KSZ8091) with ARP/ping/UDP; text commands and a board-initiated stream on UDP 5000. Candidate transport for the `arm_bridge` link instead of USB serial |
| `esp32s3_*` | ESP32-S3 test partners for UART and CAN (TWAI) |

### 8.3 How the firmware side will eventually work (proposed)

1. **PC side, `arm_bridge` node (new, in `src/`):**
   - subscribes to `/joint_states`;
   - converts URDF rad to per-joint output degrees (sign, offset, see §8.4);
   - streams the targets over USB serial to the S32K344 at 50–100 Hz;
   - sends arm/disarm, e-stop and keepalive;
   - publishes the measured positions it gets back on `/joint_states_measured`, plus a fault/state topic.

   The link should be binary and framed (CRC'd), not the debug text protocol. RoboCorea's `MSG_ARM_JOINTS` (6 × int16, deg × 100) is a proven precedent.
2. **S32K344 firmware:**
   - grows `s32k344_odrive_ctl` from 1 joint to 6, with three driver back-ends: ODrive CANSimple, ZE300 and LKTech;
   - keeps the **arm lifecycle** from RoboCorea: boot PASSIVE (no enable, no motion), then MSG_ARM_INIT, which enables each joint, captures the zero and confirms closed loop, then READY. Any latched fault puts it in FAULT and it rejects motion until re-armed;
   - keeps the **safety rules** in firmware: soft joint limits, trajectory velocity/acceleration caps, a keepalive timeout that releases the motors, and idle on axis error or lost heartbeat;
   - reports encoder estimates (ODrive `0x209` at 100 Hz, ZE300/LKTech polled) back to the PC.
3. **Close the loop later:** the servo re-seeds from measured q (`solver.reset(q_meas)`) on enable and after faults. The QP structure also allows a lag-aware command (limit the command to measured q + a small window).

### 8.4 Conventions the bridge must get right (verify on the bench)
- **Zero:** the firmware captures zero at enable. The arm must be enabled in the stowed pose, which is URDF q = 0, or `initial_positions` must be set to the real pose.
- **Signs:** RoboCorea's firmware soft limits are J2 0..180° and J3 −200..0°, while the URDF has J2 −180..0° and J3 0..200°. So J2 and J3 are probably **negated** between URDF and firmware degrees. J1 and J4–J6 are symmetric (±90°), so their signs are unknown. Jog each joint +10° and check against RViz before any Cartesian motion.

### 8.5 Speed mismatch
RoboCorea's firmware ramps J1–J3 at about 20°/s (45°/s²) and J4–J6 at about 40°/s. The servo currently allows 1.5 rad/s (86°/s) per joint. Before driving hardware, either:
- set `max_joint_speed` in `config/servo.yaml`, plus the solver's acceleration limit, to what the motors and firmware really do; or
- close the loop. Otherwise the open-loop command runs ahead of the arm.

---

## 9. Prior systems and history (context for decisions)

- **`~/RoboCorea/`** is the previous full robot stack: ROS 2 workspace, ESP32 firmware, GUI and digital twin.
  - `software/ros2_ws/src/arm_teleop` has the SDLS servo, closed-form `arm_ik.py`, FCL self/body collision and RRT go-to-pose.
  - `esp32_bridge` carried `/joint_states` to the ESP32 ARM board as `MSG_ARM_JOINTS`.
  - `reference/architecture.md` describes that whole system.
  - Treat it as read-only reference.
- **The user's history:** they tried MoveIt 2 Servo, which froze at singularities, then a custom DLS servo, which crawled and swerved, then the SDLS above. They kept hitting singularity problems, which is why this workspace benchmarked solvers rigorously before choosing.
- **This workspace (2026-11-30 to 12-01)** was built in one session with multi-agent workflows: a solver shootout, a stuck-pose hunt (stopped early; its notes are in `tools/kin_bench/wip_2026-11-30/trap_hunt/`) and the hybrid build, which `qp_hybrid` came out of. All outputs and notes are in `tools/kin_bench/`.

---

## 10. Open items and next steps (priority order)

1. **Drive `qp_hybrid` by hand** (keyboard now, pad later) and decide whether its stop-at-a-limit behaviour feels better than qp_dik's sideways creep (§6.4). Switching back is one line in `config/servo.yaml`.
2. **Test on a real Xbox pad** (`input:=joy`). Confirm the axis and trigger indices on this machine's `joy_node`: triggers rest at +1, and SDL reports 0 until first touched, which `joy_mapping` already handles.
3. **`arm_bridge` + S32K344 6-joint firmware** (§8). Do the bench sign and zero checks first, and match the speed limits (§8.5).
4. **Measured-q feedback:** re-seed on enable and fault, and test lag injection (the hybrid verifier covers a first-order-lag case).
5. **Collision avoidance:** port RoboCorea's FCL look-ahead damper (self + chassis + live flippers) as linear QP rows. With no redundancy these create dead zones, so surface them on the status topic.
6. **Tool frame (TCP)** for the real gripper. This changes the Jacobian lever arm, so re-run the gates.
7. **C++ port** of the servo node and solver, if Python timing is marginal on the robot PC.

### Handover checklist for a new agent
- Read this file, then `src/arm_servo/README.md`, then `src/arm_servo/docs/kinematics_options.md`, then `reference/README.md`.
- Build with ROS sourced (§3) and run `ros2 launch arm_servo servo.launch.py`.
- Before changing a solver: run `tools/kin_bench/hybrid/gates.py --full` on the old and new versions and compare, then `tools/e2e/e2e_run.sh`. Never adopt a solver that fails a gate the current default passes, unless the conflict is measured and written up in §6.4. The gates also miss node-level effects (hold+reset, chatter), so re-run the verifier scripts in `tools/kin_bench/hybrid/verify/` for anything touching stops, the elbow band or the wrist swing.
- Never send motion to hardware without firmware-side limits, timeouts and a verified sign/zero mapping.
- Ask the user before using shared serial ports or flashing boards.
