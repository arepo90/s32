#!/usr/bin/env python3
"""Keyboard -> /joy emulator (Xbox layout) for testing without a controller.

Opens a small window; while it has focus, HELD keys act like a deflected stick
or pressed button, and releasing every key is a centred stick. It publishes the
same sensor_msgs/Joy layout as ``joy joy_node`` with an Xbox pad, so the servo
runs exactly the code path the real controller will use.

X11 auto-repeat sends release+press pairs while a key is held; releases are
debounced so a held key stays held, and losing window focus releases everything.
"""

import tkinter as tk

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

# key -> (kind, index, sign)   axes: 0 LX 1 LY 2 LT 3 RX 4 RY 5 RT   buttons: Xbox order
KEYMAP = {
    'w': ('axis', 1, +1), 's': ('axis', 1, -1),       # forward / back      (LY)
    'a': ('axis', 0, +1), 'd': ('axis', 0, -1),       # left / right        (LX)
    'r': ('axis', 4, +1), 'f': ('axis', 4, -1),       # up / down           (RY)
    'q': ('axis', 3, +1), 'e': ('axis', 3, -1),       # yaw left / right    (RX)
    'i': ('trigger', 2, 1), 'k': ('trigger', 5, 1),   # pitch up / down     (LT / RT)
    'j': ('button', 4, 1), 'l': ('button', 5, 1),     # roll - / +          (LB / RB)
    'x': ('button', 2, 1),                            # cycle speed         (X)
    't': ('button', 3, 1),                            # world/tool rotation (Y)
    'g': ('button', 7, 1),                            # go to ready pose    (Start)
    'h': ('button', 6, 1),                            # go to home pose     (Back)
    'space': ('button', 8, 1),                        # hold = freeze       (Guide)
}
SHIFT = {'shift_l', 'shift_r'}

HELP = """\
Keep this window focused. Hold keys to move; release = centred stick.

  W / S   forward / back          Q / E   yaw left / right
  A / D   left / right            I / K   pitch up / down
  R / F   up / down               J / L   roll  - / +
  Shift   (hold) fine: 30% stick  Space   (hold) freeze

  X  cycle speed 100/50/25%       T  rotate in world <-> tool frame
  G  go to ready pose             H  go to home (stow) pose
"""


class KeyboardJoy(Node):
    def __init__(self):
        super().__init__('keyboard_joy')
        self.declare_parameter('rate', 50.0)
        self.declare_parameter('fine_scale', 0.3)
        self.declare_parameter('release_debounce_ms', 40)
        self.rate = float(self.get_parameter('rate').value)
        self.fine = float(self.get_parameter('fine_scale').value)
        self.debounce = int(self.get_parameter('release_debounce_ms').value)
        self.pub = self.create_publisher(Joy, '/joy', 10)
        self.held = set()
        self.pending_release = {}

        self.root = tk.Tk()
        self.root.title('arm_servo keyboard joystick')
        tk.Label(self.root, text=HELP, font=('TkFixedFont', 11), justify='left').pack(padx=12, pady=(10, 4))
        self.status = tk.Label(self.root, font=('TkFixedFont', 11, 'bold'), justify='left', anchor='w')
        self.status.pack(fill='x', padx=12, pady=(0, 10))
        self.root.bind('<KeyPress>', self._press)
        self.root.bind('<KeyRelease>', self._release)
        self.root.bind('<FocusOut>', lambda e: self._release_all())
        self.root.protocol('WM_DELETE_WINDOW', self.root.quit)
        self.root.after(0, self._tick)
        self.root.focus_force()

    @staticmethod
    def _key(event):
        return event.keysym.lower()

    def _press(self, event):
        k = self._key(event)
        job = self.pending_release.pop(k, None)
        if job is not None:                 # auto-repeat: release immediately followed by press
            self.root.after_cancel(job)
        self.held.add(k)

    def _release(self, event):
        k = self._key(event)
        if k in self.pending_release:
            self.root.after_cancel(self.pending_release[k])
        self.pending_release[k] = self.root.after(self.debounce, self._do_release, k)

    def _do_release(self, k):
        self.pending_release.pop(k, None)
        self.held.discard(k)

    def _release_all(self):
        for job in self.pending_release.values():
            self.root.after_cancel(job)
        self.pending_release.clear()
        self.held.clear()

    def build_joy(self):
        axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]   # triggers rest at +1
        buttons = [0] * 11
        mag = self.fine if self.held & SHIFT else 1.0
        for k in self.held:
            if k not in KEYMAP:
                continue
            kind, i, sign = KEYMAP[k]
            if kind == 'axis':
                axes[i] = max(-1.0, min(1.0, axes[i] + sign * mag))
            elif kind == 'trigger':
                axes[i] = 1.0 - 2.0 * mag
            else:
                buttons[i] = 1
        return axes, buttons

    def _tick(self):
        if not rclpy.ok():                  # Ctrl-C / launch shutdown: close the window cleanly
            self.root.quit()
            return
        axes, buttons = self.build_joy()
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'keyboard'
        msg.axes = axes
        msg.buttons = buttons
        self.pub.publish(msg)
        focused = self.root.focus_get() is not None
        keys = ' '.join(sorted(k.upper() for k in self.held if k in KEYMAP or k in SHIFT)) or '(none)'
        self.status.config(text=f'held: {keys}' if focused else 'NOT FOCUSED - click this window to drive',
                           fg='#1a7f37' if focused else '#b42318')
        rclpy.spin_once(self, timeout_sec=0.0)
        self.root.after(int(1000 / self.rate), self._tick)

    def run(self):
        self.root.mainloop()


def main():
    rclpy.init()
    node = KeyboardJoy()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
