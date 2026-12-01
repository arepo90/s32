"""Arm servo bring-up: robot model + servo + input + RViz.

    ros2 launch arm_servo servo.launch.py                    # keyboard window (default)
    ros2 launch arm_servo servo.launch.py input:=joy         # Xbox pad via joy_node
    ros2 launch arm_servo servo.launch.py input:=none        # bring your own /joy
    ros2 launch arm_servo servo.launch.py solver:=null_escape rviz:=false flippers:=false

Output for the firmware: /joint_states (Joint1..Joint6, rad), from servo_node.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    desc_share = get_package_share_directory('arm_description')
    share = get_package_share_directory('arm_servo')
    with open(os.path.join(desc_share, 'urdf', 'dicerox_full.urdf')) as f:
        robot_description = f.read()
    params = os.path.join(share, 'config', 'servo.yaml')

    servo_overrides = {'robot_description': robot_description}
    if arg('solver'):
        servo_overrides['solver'] = arg('solver')

    nodes = [
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description}]),
        Node(package='arm_servo', executable='servo_node', name='servo_node', output='screen',
             parameters=[params, servo_overrides]),
    ]
    if arg('flippers') == 'true':
        nodes.append(Node(package='arm_servo', executable='zero_joints', name='zero_joints'))
    if arg('input') == 'keyboard':
        nodes.append(Node(package='arm_servo', executable='keyboard_joy', name='keyboard_joy',
                          output='screen', parameters=[params]))
    elif arg('input') == 'joy':
        nodes.append(Node(package='joy', executable='joy_node', name='joy_node', parameters=[params]))
    if arg('rviz') == 'true':
        nodes.append(Node(package='rviz2', executable='rviz2', name='rviz2',
                          arguments=['-d', os.path.join(share, 'rviz', 'servo.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('input', default_value='keyboard', choices=['keyboard', 'joy', 'none'],
                              description='keyboard = emulator window, joy = joy_node (Xbox pad), none = external /joy'),
        DeclareLaunchArgument('solver', default_value='', description='override config/servo.yaml solver'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('flippers', default_value='true', choices=['true', 'false'],
                              description='publish the 4 flipper joints at 0 so the chassis renders'),
        OpaqueFunction(function=_setup),
    ])
