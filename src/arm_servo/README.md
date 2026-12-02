# arm_servo: Cartesian joystick servo for the dicerox arm

Moves the end effector (Link6) in x/y/z and roll/pitch/yaw from an Xbox
controller on `/joy`, or from a keyboard window, and publishes the resulting
joint command on **`/joint_states`** (`Joint1..Joint6`, rad, 100 Hz). That
topic is the interface for the firmware side.

```
/joy ──► servo_node ──► /joint_states ──► robot_state_publisher ──► RViz
          │  joy_mapping → ramp → world→base → solver.step → safety clamps
          └─ ~/status (JSON: mode, speed, sigma_min, EE xyz, q)
```

## Run

```bash
cd ~/s32
source /opt/ros/humble/setup.bash      # build with ROS sourced, or install/setup.bash won't chain to it
colcon build --symlink-install --packages-select arm_description arm_servo
source install/setup.bash
ros2 launch arm_servo servo.launch.py                 # keyboard window + RViz
ros2 launch arm_servo servo.launch.py input:=joy      # Xbox pad (joy_node)
tools/e2e/e2e_run.sh [solver]                         # end-to-end test (isolated, no RViz)
```

Launch args: `input:=keyboard|joy|none`, `solver:=<name>`, `rviz:=true|false`,
`flippers:=true|false` (publishes the 4 flipper joints at 0 so the chassis renders).

## Controls

| Action | Xbox | Keyboard (hold) |
|---|---|---|
| forward / back (world x) | left stick Y | W / S |
| left / right (world y) | left stick X | A / D |
| up / down (world z) | right stick Y | R / F |
| yaw | right stick X | Q / E |
| pitch up / down | LT / RT | I / K |
| roll − / + | LB / RB | J / L |
| fine (30 %) | partial stick | Shift |
| cycle speed 100/50/25 % | X | X |
| rotations in world ↔ tool frame | Y | T |
| go to ready pose | Start | G |
| go to home (stow, q = 0) pose | Back | H |
| freeze (hold) | Guide | Space |

Translations are always in `world_link` (z up). Rotations are about the Link6
origin, around world axes by default or around Link6's own axes in tool mode.
Releasing everything means a centred stick: the arm holds exactly still. The
keyboard window must have focus; losing focus releases all keys.

## Behaviour and safety

- **Open loop.** `q` is the integrated command, seeded from `initial_positions`
  (default all zeros, the firmware's boot pose). If the real arm boots
  elsewhere, change that first.
- **Command ramp.** The command is ramped at `linear_accel` / `angular_accel`, so
  key presses don't become joint-velocity steps.
- **Safety net.** Regardless of the solver, every tick the node rejects
  non-finite output, clamps each joint to `max_joint_speed` and clamps to the
  URDF limits.
- **Pose moves.** Start/Back (G/H) run a minimum-jerk joint move to the
  ready/home pose at `pose_move_speed` × `max_joint_speed`. Any stick input
  cancels the move.
- **No stick input.** With no `/joy` for `joy_timeout`, the command stops.
- **Stuck explanations.** If the stick is held but the arm barely moves, the node logs why
  (joint limit, singularity or solver trap) plus the solver's own reason when it has one,
  e.g. `(solver: blocked: J5 at -limit)`. The same text is in `~/status` (`stuck`, `limiting`).

All parameters are in `config/servo.yaml`.

## Solvers

`arm_servo/solvers/*.py` share one contract, so they are interchangeable:
`make_solver(kin, dt, **params)`, `reset(q0)`, `step(q, twist_base) -> q_next`.
Pick one with `solver:` in the config or `solver:=` on the launch line. They
come from an offline benchmark of singularity-handling approaches on this
URDF: the wrist (J5 = 0), the elbow at full stretch, the shoulder (wrist centre
on J1), joint limits, and starting from the singular q = 0 boot pose.

| solver | status |
|---|---|
| `qp_hybrid` (default) | `qp_dik` plus 8 grafts. No J4/J6 whip on small sticks (12 vs 144 rad/m). Stops instead of creeping sideways when a joint is pinned at a limit, and says which joint (`limiting` in the status). Better at the shoulder axis and out of the q=0 corner. Brakes on NaN or out-of-range input. Costs: more stops at limits; small rotations within ~0.1 rad of a straight wrist wait ~1.5 s before the wrist swings. Details and numbers: top-level README §6.4. |
| `qp_dik` | The un-grafted core: constrained QP with hard position/velocity/acceleration bounds; slows down rather than bending the path. Best holdout progress (0.78), but small sticks near a straight wrist swing J4/J6 fast, and with a joint at a limit it creeps sideways instead of stopping. |
| `null_escape` | Previous interim default. Best out of the q=0 corner, but freezes under gentle input near the wrist (stuck 23% on holdout). |
| `decoupled_wrist` | Arm/wrist split. Freezes at exact stretch / exactly over the J1 axis. |
| `dls_tuned` | Plain adaptive DLS fallback. Bends the path near singularities; can park J3 at its limit after a long outward push. |
