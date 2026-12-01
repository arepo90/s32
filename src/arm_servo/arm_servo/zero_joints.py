#!/usr/bin/env python3
"""Publish fixed positions for joints nobody else drives (default: the four
flippers at 0), so robot_state_publisher can place the whole robot in RViz.

Kept separate from servo_node so /joint_states from the servo carries only the
arm joints the firmware consumes. Disable with ``flippers:=false`` once a real
flipper_state publisher exists.
"""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState


class ZeroJoints(Node):
    def __init__(self):
        super().__init__('zero_joints')
        self.declare_parameter('joints', ['Flipper1J', 'Flipper2J', 'Flipper3J', 'Flipper4J'])
        self.declare_parameter('positions', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('rate', 10.0)
        self.names = list(self.get_parameter('joints').value)
        self.pos = [float(v) for v in self.get_parameter('positions').value]
        if len(self.pos) != len(self.names):
            raise ValueError('joints and positions must have the same length')
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.create_timer(1.0 / float(self.get_parameter('rate').value), self._tick)

    def _tick(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.names
        msg.position = self.pos
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = ZeroJoints()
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
