"""Xbox-style sensor_msgs/Joy -> end-effector velocity command.

Default indices match ROS 2 Humble ``joy joy_node`` with an Xbox pad (xpad):

    axes:    0 LX (left=+1)  1 LY (up=+1)  2 LT (rest +1, pressed -1)
             3 RX (left=+1)  4 RY (up=+1)  5 RT (rest +1, pressed -1)  6 DX  7 DY
    buttons: 0 A  1 B  2 X  3 Y  4 LB  5 RB  6 Back  7 Start  8 Guide

The bundled ``keyboard_joy`` window publishes exactly this layout.

Cartesian layout (command frame = world_link, z up; same feel as arm_teleop):

    LY  forward/back (+x)     LX  left/right (+y)     RY  up/down (+z)
    RX  yaw (about z)         RT/LT  pitch (about y)  RB/LB  roll (about x)
    X   cycle speed 100/50/25 %    Y  toggle rotation frame world <-> tool
    Start  go to ready pose   Back  go to home (stow) pose   Guide (hold)  freeze
"""

from dataclasses import dataclass, field

import numpy as np

AXES = dict(lx=0, ly=1, lt=2, rx=3, ry=4, rt=5)
BUTTONS = dict(a=0, b=1, x=2, y=3, lb=4, rb=5, back=6, start=7, guide=8)


def deadzone(v, dz):
    if abs(v) < dz:
        return 0.0
    return float(np.sign(v)) * (abs(v) - dz) / (1.0 - dz)


@dataclass
class JoyCommand:
    lin: np.ndarray = field(default_factory=lambda: np.zeros(3))   # unit-scaled [-1, 1]
    ang: np.ndarray = field(default_factory=lambda: np.zeros(3))   # unit-scaled [-1, 1]
    freeze: bool = False
    pressed: set = field(default_factory=set)                      # buttons with a rising edge this message


class JoyMapper:
    def __init__(self, axes=None, buttons=None, stick_deadzone=0.1, trigger_deadzone=0.1,
                 trigger_rest=1.0, trigger_pressed=-1.0):
        self.ax = dict(AXES, **(axes or {}))
        self.bt = dict(BUTTONS, **(buttons or {}))
        self.dz = stick_deadzone
        self.tdz = trigger_deadzone
        self.t_rest = trigger_rest
        self.t_pressed = trigger_pressed
        self._prev_buttons = []
        # SDL reports triggers as exactly 0.0 until they are first touched; with
        # rest=+1 that would read as half-pressed, so a trigger only counts once
        # it has reported a non-zero value.
        self._trigger_live = {'lt': False, 'rt': False}

    def _axis(self, axes, name):
        i = self.ax[name]
        return float(axes[i]) if i < len(axes) else 0.0

    def _button(self, buttons, name):
        i = self.bt[name]
        return bool(buttons[i]) if i < len(buttons) else False

    def _trigger(self, axes, name):
        raw = self._axis(axes, name)
        if raw != 0.0:
            self._trigger_live[name] = True
        if not self._trigger_live[name]:
            return 0.0
        v = (self.t_rest - raw) / (self.t_rest - self.t_pressed)
        v = min(max(v, 0.0), 1.0)
        return 0.0 if v < self.tdz else (v - self.tdz) / (1.0 - self.tdz)

    def map(self, axes, buttons):
        c = JoyCommand()
        s = lambda n: deadzone(self._axis(axes, n), self.dz)  # noqa: E731
        c.lin[:] = [s('ly'), s('lx'), s('ry')]
        roll = float(self._button(buttons, 'rb')) - float(self._button(buttons, 'lb'))
        pitch = self._trigger(axes, 'rt') - self._trigger(axes, 'lt')
        c.ang[:] = [roll, pitch, s('rx')]
        for v in (c.lin, c.ang):
            n = np.max(np.abs(v))
            if n > 1.0:
                v /= n
        c.freeze = self._button(buttons, 'guide')
        prev = self._prev_buttons
        for name, i in self.bt.items():
            if i < len(buttons) and buttons[i] and not (i < len(prev) and prev[i]):
                c.pressed.add(name)
        self._prev_buttons = list(buttons)
        return c
