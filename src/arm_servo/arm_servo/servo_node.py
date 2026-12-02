#!/usr/bin/env python3
"""Cartesian joystick servo: /joy -> solver -> /joint_states.

Every tick (``publish_rate``, default 100 Hz):

1. Map the latest /joy message to a unit command (``joy_mapping``), scale it to
   m/s and rad/s, and ramp it with linear/angular acceleration limits so key or
   stick steps don't become joint-velocity steps.
2. Convert it from the command frame (world_link, z up; rotations optionally in
   the tool frame) to the arm's base frame.
3. ``solver.step(q, twist)`` -> next joint command (see ``arm_servo.solvers``).
4. Safety net, independent of the solver: finite check, per-joint speed clamp,
   position-limit clamp.
5. Publish the command on /joint_states (Joint1..Joint6, rad).

The output is open loop: q is the integrated command, seeded from
``initial_positions`` (the firmware's boot pose, q = 0). Start/Back run a
smooth joint-space move to the ready/home pose; any stick input cancels it.
"""

import json

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from arm_servo import solvers
from arm_servo.joy_mapping import JoyMapper
from arm_servo.kinematics import ArmKin
from arm_servo.stuck_monitor import StuckMonitor, describe_command

SPEED_STEPS = [1.0, 0.5, 0.25]


def ramp(cur, tgt, max_step):
    d = tgt - cur
    n = np.linalg.norm(d)
    return tgt.copy() if n <= max_step else cur + d * (max_step / n)


class PoseMove:
    """Synchronised minimum-jerk joint-space move whose peak speed is ``vmax``."""

    def __init__(self, q0, q1, vmax):
        self.q0, self.q1 = q0.copy(), q1.copy()
        # min-jerk peak speed = 1.875 * average speed
        self.T = max(float(np.max(1.875 * np.abs(q1 - q0) / vmax)), 1e-3)
        self.t = 0.0

    def step(self, dt):
        self.t = min(self.t + dt, self.T)
        s = self.t / self.T
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        return self.q0 + s * (self.q1 - self.q0), self.t >= self.T


class ServoNode(Node):
    def __init__(self):
        super().__init__('servo_node')
        dp = self.declare_parameter
        dp('robot_description', '')
        dp('base_frame', 'base_link')
        dp('tip_frame', 'Link6')
        dp('command_frame', 'world_link')
        dp('solver', 'qp_hybrid')
        dp('solver_params', '{}')
        dp('publish_rate', 100.0)
        dp('max_joint_speed', 1.5)
        dp('max_linear_speed', 0.15)
        dp('max_angular_speed', 0.5)
        dp('linear_accel', 1.5)
        dp('angular_accel', 5.0)
        dp('joy_timeout', 0.5)
        dp('stick_deadzone', 0.1)
        dp('trigger_deadzone', 0.1)
        dp('trigger_rest', 1.0)
        dp('trigger_pressed', -1.0)
        dp('rotation_frame', 'world')
        dp('initial_positions', [0.0] * 6)
        dp('home_pose', [0.0] * 6)
        dp('ready_pose', [0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
        dp('pose_move_speed', 0.5)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        urdf = p('robot_description')
        if not urdf:
            raise RuntimeError('robot_description parameter is empty')
        self.kin = ArmKin(urdf, p('base_frame'), p('tip_frame'), p('command_frame'), p('max_joint_speed'))
        self.dt = 1.0 / float(p('publish_rate'))
        self.solver_name = p('solver')
        self.solver = solvers.load(self.solver_name).make_solver(self.kin, self.dt, **json.loads(p('solver_params')))
        self.mapper = JoyMapper(stick_deadzone=p('stick_deadzone'), trigger_deadzone=p('trigger_deadzone'),
                                trigger_rest=p('trigger_rest'), trigger_pressed=p('trigger_pressed'))
        self.v_max, self.w_max = float(p('max_linear_speed')), float(p('max_angular_speed'))
        self.a_lin, self.a_ang = float(p('linear_accel')), float(p('angular_accel'))
        self.joy_timeout = float(p('joy_timeout'))
        self.tool_rot = p('rotation_frame') == 'tool'
        self.poses = {'home': self._pose(p('home_pose')), 'ready': self._pose(p('ready_pose'))}
        self.pose_vmax = float(p('pose_move_speed')) * self.kin.vmax

        self.q = self._pose(p('initial_positions'))
        self.solver.reset(self.q.copy())
        self.cmd = np.zeros(6)            # ramped command, command frame [v; w]
        self.joy = None
        self.joy_stamp = None
        self.speed_idx = 0
        self.move = None
        self.freeze = False
        self.idle = True
        self.settle_ticks = 0
        self.max_settle_ticks = int(0.5 / self.dt)
        self.last_qd = np.zeros(self.kin.n)
        self.stuck = StuckMonitor(self.kin, self.dt)

        self.js_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.status_pub = self.create_publisher(String, '~/status', 10)
        self.create_subscription(Joy, '/joy', self._on_joy, 10)
        self.create_service(Trigger, '~/go_home', lambda rq, rs: self._srv_move('home', rs))
        self.create_service(Trigger, '~/go_ready', lambda rq, rs: self._srv_move('ready', rs))
        self.create_timer(self.dt, self._tick)
        self.create_timer(0.2, self._publish_status)
        self.get_logger().info(
            f'servo up: solver={self.solver_name} ({", ".join(solvers.available())} available), '
            f'{1 / self.dt:.0f} Hz, joints {self.kin.joint_names}, start q={np.round(self.q, 3).tolist()}')

    def _pose(self, values):
        q = np.asarray(values, float)
        if q.shape != (self.kin.n,):
            raise ValueError(f'pose needs {self.kin.n} values, got {list(values)}')
        return np.clip(q, self.kin.lower, self.kin.upper)

    def _start_move(self, name):
        self.move = PoseMove(self.q, self.poses[name], self.pose_vmax)
        self.cmd[:] = 0.0
        self.stuck.reset()
        self.get_logger().info(f'moving to {name} pose ({self.move.T:.1f} s)')

    def _srv_move(self, name, response):
        self._start_move(name)
        response.success = True
        response.message = f'moving to {name} ({self.move.T:.1f} s)'
        return response

    def _on_joy(self, msg):
        self.joy = self.mapper.map(msg.axes, msg.buttons)
        self.joy_stamp = self.get_clock().now()
        ev = self.joy.pressed
        if 'x' in ev:
            self.speed_idx = (self.speed_idx + 1) % len(SPEED_STEPS)
            self.get_logger().info(f'speed {SPEED_STEPS[self.speed_idx]:.0%}')
        if 'y' in ev:
            self.tool_rot = not self.tool_rot
            self.get_logger().info(f'rotation frame: {"tool" if self.tool_rot else "world"}')
        if 'start' in ev:
            self._start_move('ready')
        if 'back' in ev:
            self._start_move('home')

    def _target_command(self):
        """Unit joy command -> scaled [v; w] in the command frame (zeros if stale/frozen)."""
        j = self.joy
        if j is None or (self.get_clock().now() - self.joy_stamp).nanoseconds * 1e-9 > self.joy_timeout:
            self.freeze = False
            return np.zeros(6), False
        self.freeze = j.freeze
        if j.freeze:
            return np.zeros(6), False
        s = SPEED_STEPS[self.speed_idx]
        v = j.lin * self.v_max * s
        w = j.ang * self.w_max * s
        if self.tool_rot:
            R_wt = self.kin.R_world_base @ self.kin.fk(self.q)[:3, :3]
            w = R_wt @ w
        active = bool(np.any(j.lin) or np.any(j.ang))
        return np.concatenate([v, w]), active

    def _tick(self):
        tgt, active = self._target_command()
        if self.move is not None:
            if active or self.freeze:
                self.get_logger().info('pose move cancelled')
                self.move = None
                self.solver.reset(self.q.copy())
            else:
                q_next, done = self.move.step(self.dt)
                if done:
                    self.move = None
                    self.solver.reset(q_next.copy())
                self._publish(q_next)
                return

        self.cmd[:3] = ramp(self.cmd[:3], tgt[:3], self.a_lin * self.dt)
        self.cmd[3:] = ramp(self.cmd[3:], tgt[3:], self.a_ang * self.dt)
        if not np.any(self.cmd):
            if not self.idle:
                # Stick released: let the solver brake within its own acceleration limits
                # (a one-tick stop is a velocity step on real motors), then hold exactly.
                if self.settle_ticks < self.max_settle_ticks:
                    self.settle_ticks += 1
                    q_next = self._step_solver(np.zeros(6))
                    if np.max(np.abs(q_next - self.q)) > 1e-6:
                        self._publish(q_next)
                        return
                self.idle = True
                self.settle_ticks = 0
                self.solver.reset(self.q.copy())
                self.stuck.reset()
            self._publish(self.q)
            return
        self.idle = False
        self.settle_ticks = 0
        R_bw = self.kin.R_world_base.T
        twist = np.concatenate([R_bw @ self.cmd[:3], R_bw @ self.cmd[3:]])
        q_next = self._step_solver(twist)
        q_old = self.q.copy()
        self._publish(q_next)
        reason = self.stuck.update(q_old, self.q, twist)
        if reason:
            limiting = self._solver_info().get('limiting')
            solver_says = f' (solver: {limiting})' if limiting else ''
            self.get_logger().warn(f'not moving on [{describe_command(self.cmd)}]: {reason}{solver_says} '
                                   f'| q={np.round(self.q, 3).tolist()}')

    def _solver_info(self):
        """The solver's own diagnostics (qp_hybrid has ``info()``); {} if it has none or it fails."""
        info = getattr(self.solver, 'info', None)
        if info is None:
            return {}
        try:
            return info()
        except Exception:  # noqa: BLE001 - diagnostics must never break the servo
            return {}

    def _step_solver(self, twist):
        try:
            return np.asarray(self.solver.step(self.q.copy(), twist), float).reshape(self.kin.n)
        except Exception as e:  # noqa: BLE001 - never let a solver bug kill the output stream
            self.get_logger().error(f'solver {self.solver_name} raised {type(e).__name__}: {e}; holding',
                                    throttle_duration_sec=1.0)
            self.solver.reset(self.q.copy())
            return self.q.copy()

    def _publish(self, q_next):
        if not np.all(np.isfinite(q_next)):
            self.get_logger().error('non-finite solver output; holding', throttle_duration_sec=1.0)
            q_next = self.q.copy()
            self.solver.reset(q_next.copy())
        step = np.clip(q_next - self.q, -self.kin.vmax * self.dt, self.kin.vmax * self.dt)
        q_new = np.clip(self.q + step, self.kin.lower, self.kin.upper)
        if not np.allclose(q_new, q_next, atol=1e-9):
            self.solver.reset(q_new.copy())     # keep solver state consistent with what was sent
        self.last_qd = (q_new - self.q) / self.dt
        self.q = q_new
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.kin.joint_names)
        msg.position = self.q.tolist()
        msg.velocity = self.last_qd.tolist()
        self.js_pub.publish(msg)

    def _publish_status(self):
        mode = 'pose-move' if self.move else ('frozen' if self.freeze else 'servo')
        smin = self.kin.sigma_min(self.q)
        p = self.kin.T_world_base @ self.kin.fk(self.q)
        self.status_pub.publish(String(data=json.dumps(dict(
            mode=mode, solver=self.solver_name, speed=SPEED_STEPS[self.speed_idx],
            rotation_frame='tool' if self.tool_rot else 'world',
            sigma_min=round(smin, 4), wrist_straight=bool(abs(self.q[4]) < 0.1),
            stuck=self.stuck.last_reason if self.stuck.reported else '',
            limiting=self._solver_info().get('limiting', ''),
            ee_xyz_world=np.round(p[:3, 3], 4).tolist(), q=np.round(self.q, 4).tolist()))))


def main():
    rclpy.init()
    node = ServoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        if rclpy.ok():
            raise       # a real error; otherwise it's rclpy's shutdown race on Ctrl-C
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
