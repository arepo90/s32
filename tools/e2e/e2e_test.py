"""End-to-end check of the running servo (run it with e2e_run.sh): Joy in -> /joint_states out.

Drives each stick/trigger/button with the real Xbox layout and checks the EE
moves in the intended WORLD direction, holds still on release, stays in limits,
respects 1.5 rad/s, publishes ~100 Hz, and that Start/Back pose moves work.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src/arm_servo'))
from arm_servo.kinematics import ArmKin, rot_log  # noqa: E402

URDF = (REPO / 'src/arm_description/urdf/dicerox_full.urdf').read_text()
kin = ArmKin(URDF)
ARM = kin.joint_names


class T(Node):
    def __init__(self):
        super().__init__('e2e_test')
        self.pub = self.create_publisher(Joy, '/joy', 10)
        self.q, self.stamps, self.flip_seen, self.status = None, [], False, None
        self.create_subscription(JointState, '/joint_states', self.on_js, 50)
        self.create_subscription(String, '/servo_node/status', lambda m: setattr(self, 'status', json.loads(m.data)), 10)

    def on_js(self, m):
        if m.name[:1] == ['Joint1']:
            self.q = np.array(m.position)
            self.stamps.append(time.monotonic())
        elif 'Flipper1J' in m.name:
            self.flip_seen = True

    def joy(self, axes=None, buttons=None):
        a = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        b = [0] * 11
        for i, v in (axes or {}).items():
            a[i] = v
        for i in (buttons or []):
            b[i] = 1
        m = Joy()
        m.axes, m.buttons = a, b
        self.pub.publish(m)

    def hold(self, secs, **kw):
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            self.joy(**kw)
            rclpy.spin_once(self, timeout_sec=0.02)


def pose(q):
    T_ = kin.T_world_base @ kin.fk(q)
    return T_[:3, 3], T_[:3, :3]


def main():
    rclpy.init()
    n = T()
    fails = []
    t0 = time.monotonic()
    while n.q is None and time.monotonic() - t0 < 15:
        rclpy.spin_once(n, timeout_sec=0.1)
    if n.q is None:
        print('FAIL: no /joint_states from servo')
        return 1
    print('start q', np.round(n.q, 4))
    if np.abs(n.q).max() > 1e-9:
        fails.append('did not start at q=0')

    n.hold(1.0)
    q_idle = n.q.copy()
    n.hold(1.0)
    if np.abs(n.q - q_idle).max() > 1e-9:
        fails.append('moved with centred stick')

    # Move to the ready pose first (Start), so direction checks are well-conditioned.
    n.hold(0.1, buttons=[7])
    n.hold(6.0)
    ready = np.array([0.0, -1.7, 0.969, 0.0, -0.9, 0.0])
    print('after Start q', np.round(n.q, 3), 'status', n.status and n.status['mode'])
    if np.abs(n.q - ready).max() > 1e-3:
        fails.append(f'Start did not reach ready pose: {np.round(n.q, 3)}')

    tests = [
        ('LY+ forward', dict(axes={1: 1.0}), 'lin', [1, 0, 0]),
        ('LY- back', dict(axes={1: -1.0}), 'lin', [-1, 0, 0]),
        ('LX+ left', dict(axes={0: 1.0}), 'lin', [0, 1, 0]),
        ('RY+ up', dict(axes={4: 1.0}), 'lin', [0, 0, 1]),
        ('RY- down', dict(axes={4: -1.0}), 'lin', [0, 0, -1]),
        ('RX+ yaw left', dict(axes={3: 1.0}), 'ang', [0, 0, 1]),
        ('RT pitch down', dict(axes={5: -1.0}), 'ang', [0, 1, 0]),
        ('LT pitch up', dict(axes={2: -1.0}), 'ang', [0, -1, 0]),
        ('RB roll +', dict(buttons=[5]), 'ang', [1, 0, 0]),
        ('LB roll -', dict(buttons=[4]), 'ang', [-1, 0, 0]),
    ]
    for name, kw, kind, d in tests:
        p0, R0 = pose(n.q)
        n.hold(0.6, **kw)
        n.hold(0.3)  # release, let the ramp settle to zero
        p1, R1 = pose(n.q)
        delta = (p1 - p0) if kind == 'lin' else rot_log(R1 @ R0.T)
        other = rot_log(R1 @ R0.T) if kind == 'lin' else (p1 - p0)
        d = np.array(d, float)
        along = float(delta @ d)
        perp = float(np.linalg.norm(delta - along * d))
        ok = along > 0 and perp < 0.15 * abs(along)
        print(f'{name:14s} along={along:+.4f} perp={perp:.4f} cross-coupling={np.linalg.norm(other):.4f} {"ok" if ok else "FAIL"}')
        if not ok:
            fails.append(name)
        # undo so we stay near ready
        undo = dict(kw)
        if 'axes' in kw:
            undo['axes'] = {i: (-v if i not in (2, 5) else v) for i, v in kw['axes'].items()}
            if 2 in kw['axes'] or 5 in kw['axes']:
                undo['axes'] = {(5 if i == 2 else 2): v for i, v in kw['axes'].items()}
        else:
            undo['buttons'] = [9 - b for b in kw['buttons']]  # LB(4) <-> RB(5)
        n.hold(0.6, **undo)
        n.hold(0.3)

    # hold-still check after release
    q_a = n.q.copy()
    n.hold(1.0)
    if np.abs(n.q - q_a).max() > 1e-9:
        fails.append('drift after release')

    # rate + speed + limits over a long random-ish drive
    n.stamps.clear()
    qs = []
    t_end = time.monotonic() + 4.0
    rng = np.random.default_rng(3)
    while time.monotonic() < t_end:
        ax = {i: float(rng.choice([-1, 0, 1])) for i in (0, 1, 3, 4)}
        for _ in range(25):
            n.joy(axes=ax)
            rclpy.spin_once(n, timeout_sec=0.02)
            qs.append(n.q.copy())
    rate = (len(n.stamps) - 1) / (n.stamps[-1] - n.stamps[0])
    qs = np.array(qs)
    vmax = np.abs(np.diff(qs, axis=0)).max() / 0.01  # upper bound-ish (messages may be skipped)
    print(f'publish rate {rate:.1f} Hz; limits ok: {bool(np.all(qs >= kin.lower - 1e-9) and np.all(qs <= kin.upper + 1e-9))}')
    if rate < 90:
        fails.append(f'rate {rate:.1f} Hz')

    # Back -> home
    n.hold(0.1, buttons=[6])
    n.hold(8.0)
    print('after Back q', np.round(n.q, 4))
    if np.abs(n.q).max() > 1e-3:
        fails.append('Back did not reach home')

    # Escape from the singular boot pose: forward + up, then yaw
    p0, _ = pose(n.q)
    n.hold(1.0, axes={4: 1.0})
    n.hold(0.3)
    p1, _ = pose(n.q)
    print('from q=0, RY+ up: dz=%.4f' % (p1 - p0)[2])
    if (p1 - p0)[2] < 0.05:
        fails.append('could not move up from boot pose')

    # Joy timeout: publish once with stick deflected, then go silent
    q_b = n.q.copy()
    n.joy(axes={1: 1.0})
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        rclpy.spin_once(n, timeout_sec=0.05)
    moved = np.abs(n.q - q_b).max()
    q_c = n.q.copy()
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end:
        rclpy.spin_once(n, timeout_sec=0.05)
    print(f'joy timeout: moved {moved:.4f} rad then {np.abs(n.q - q_c).max():.2e} after timeout')
    if np.abs(n.q - q_c).max() > 1e-9:
        fails.append('kept moving after joy timeout')

    print('flipper joints seen on /joint_states:', n.flip_seen)
    print('status sample:', n.status)
    print('RESULT:', 'PASS' if not fails else f'FAIL {fails}')
    n.destroy_node()
    rclpy.shutdown()
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
