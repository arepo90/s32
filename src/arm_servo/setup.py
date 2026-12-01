from glob import glob

from setuptools import find_packages, setup

package_name = 'arm_servo'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RoboCorea',
    maintainer_email='nabetse069@gmail.com',
    description='Singularity-robust Cartesian joystick servo for the dicerox arm.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'servo_node = arm_servo.servo_node:main',
            'keyboard_joy = arm_servo.keyboard_joy:main',
            'zero_joints = arm_servo.zero_joints:main',
        ],
    },
)
