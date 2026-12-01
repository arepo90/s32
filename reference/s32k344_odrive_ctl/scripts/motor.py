#!/usr/bin/env python3
"""Control the GIM8108 actuator through the S32K344 board (serial -> CAN bridge).

Run `python3 scripts/motor.py` for an interactive prompt, or run commands in one go:
    python3 scripts/motor.py -c "enable; goto 30; goto -30; goto 0; idle"

Angles are degrees at the OUTPUT shaft, measured from where the shaft was at `enable` (that position is 0).
The GIM8108-48 has a 48:1 gearbox: 360 output degrees = 48 motor turns. Like RoboCorea (ODRIVE_DIR = -1),
positive output degrees mean NEGATIVE motor turns.

While the motor is enabled this script sends a keepalive every 0.5 s. If the script stops (crash, Ctrl-C, closed
terminal) the board notices after 3 s and lets the motor go idle by itself.
"""
import argparse
import glob
import sys
import threading
import time

import serial

GEAR = 48.0                     # motor turns per output turn
DIR = -1.0                      # RoboCorea ODRIVE_DIR_Jx
TURNS_PER_DEG = GEAR * DIR / 360.0   # signed: motor turns per output degree
ABS_TURNS_PER_DEG = abs(TURNS_PER_DEG)
STATE_NAMES = {0: "undefined", 1: "idle", 2: "startup", 3: "full calibration", 4: "motor calibration",
               6: "encoder index search", 7: "encoder offset calibration", 8: "closed loop"}


class Bridge:
    def __init__(self, port):
        self.ser = serial.Serial(port, 115200, timeout=0.3)
        self.lock = threading.Lock()
        self.stop_keepalive = threading.Event()
        self.origin = None      # motor turns at enable
        self.traj_vel = 2.0     # motor turns/s, refreshed from the board at start
        self.traj_accel = 4.0
        self.ser.reset_input_buffer()
        threading.Thread(target=self._keepalive, daemon=True).start()

    def _keepalive(self):
        while not self.stop_keepalive.wait(0.5):
            try:
                self.request("ping")
            except Exception:
                pass

    def request(self, line, timeout=3.0):
        """Send one line and return the reply line starting with ok/err; print unsolicited '!' lines."""
        with self.lock:
            self.ser.write((line + "\n").encode())
            end = time.time() + timeout
            while time.time() < end:
                raw = self.ser.readline().decode(errors="replace").strip()
                if not raw:
                    continue
                if raw.startswith("!"):
                    print(raw)
                elif raw.startswith(("ok", "err")):
                    return raw
            raise TimeoutError(f"no reply to '{line}'")

    def status(self):
        reply = self.request("status")
        if not reply.startswith("ok status"):
            raise RuntimeError(reply)
        return dict(item.split("=", 1) for item in reply.split()[2:])

    def deg(self, turns):
        return (turns - self.origin) / TURNS_PER_DEG


def show(bridge, st):
    pos = float(st["pos"])
    where = f"{bridge.deg(pos):+8.2f} deg" if bridge.origin is not None else f"{pos:+.4f} motor turns (raw)"
    err = int(st["err"], 16)
    print(f"state {STATE_NAMES.get(int(st['state']), st['state'])} | position {where} | "
          f"speed {float(st['vel']) / TURNS_PER_DEG:+7.1f} deg/s | error {'none' if err == 0 else hex(err)}")


def wait_arrival(bridge, target_turns, timeout):
    end = time.time() + timeout
    while time.time() < end:
        st = bridge.status()
        if int(st["enabled"]) == 0:
            raise RuntimeError("the board released the motor")
        if abs(float(st["pos"]) - target_turns) < 0.02 and abs(float(st["vel"])) < 0.1:
            return st
        time.sleep(0.1)
    return bridge.status()


def goto(bridge, deg):
    if bridge.origin is None:
        raise RuntimeError("not enabled, use `enable` first")
    target = bridge.origin + deg * TURNS_PER_DEG
    start = float(bridge.status()["pos"])
    reply = bridge.request(f"pos {target:.5f}")
    if reply.startswith("err"):
        raise RuntimeError(reply)
    travel = abs(target - start)
    timeout = travel / bridge.traj_vel + 2 * bridge.traj_vel / bridge.traj_accel + 3
    show(bridge, wait_arrival(bridge, target, timeout))


def run(bridge, line):
    words = line.split()
    if not words:
        return True
    cmd, args = words[0].lower(), words[1:]

    if cmd in ("quit", "exit", "q"):
        return False
    if cmd == "help":
        print(__doc__)
        print("commands: enable | goto <deg> | move <deg> | speed <deg/s> | accel <deg/s^2> | range <deg> | "
              "status | idle | quit")
    elif cmd == "enable":
        reply = bridge.request("enable")
        if reply.startswith("err"):
            raise RuntimeError(reply)
        bridge.origin = float(reply.split("origin=")[1].split()[0])
        rng = float(reply.split("range=")[1].split()[0]) / ABS_TURNS_PER_DEG
        print(f"enabled, this position is now 0 deg, allowed range +-{rng:.0f} deg")
    elif cmd == "idle":
        print(bridge.request("idle"))
    elif cmd == "status":
        show(bridge, bridge.status())
    elif cmd == "goto" and len(args) == 1:
        goto(bridge, float(args[0]))
    elif cmd == "move" and len(args) == 1:
        st = bridge.status()
        goto(bridge, bridge.deg(float(st["pos"])) + float(args[0]))
    elif cmd in ("speed", "accel") and len(args) == 1:
        value = abs(float(args[0])) * ABS_TURNS_PER_DEG
        if cmd == "speed":
            bridge.traj_vel = value
        else:
            bridge.traj_accel = value
        reply = bridge.request(f"traj {bridge.traj_vel:.4f} {bridge.traj_accel:.4f}")
        print(reply)
        if reply.startswith("ok traj="):  # the board caps the values, mirror what it accepted
            vel, acc = reply.split("=")[1].split(",")
            bridge.traj_vel, bridge.traj_accel = float(vel), float(acc)
    elif cmd == "range" and len(args) == 1:
        print(bridge.request(f"range {abs(float(args[0])) * ABS_TURNS_PER_DEG:.4f}"))
    else:
        print("unknown command, type help")
    return True


def find_port():
    for port in sorted(glob.glob("/dev/ttyACM*")):
        try:
            with serial.Serial(port, 115200, timeout=0.5) as s:
                s.reset_input_buffer()
                s.write(b"ping\n")
                if s.readline().decode(errors="replace").strip().startswith("ok"):
                    return port
        except (OSError, serial.SerialException):
            pass
    sys.exit("no S32K344 board found on /dev/ttyACM*. Is the control firmware flashed and the USB cable plugged in?")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--port", help="serial port (default: detect)")
    parser.add_argument("-c", "--commands", help="semicolon separated commands to run, then exit")
    args = parser.parse_args()

    bridge = Bridge(args.port or find_port())
    print("connected to the board, type help for commands")
    try:
        vel, acc = bridge.status()["traj"].split(",")
        bridge.traj_vel, bridge.traj_accel = float(vel), float(acc)
    except Exception:
        pass
    try:
        if args.commands:
            for line in args.commands.split(";"):
                print(f"> {line.strip()}")
                if not run(bridge, line):
                    break
        else:
            while True:
                try:
                    line = input("motor> ")
                except EOFError:
                    break
                try:
                    if not run(bridge, line):
                        break
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    print("error:", exc)
    except (RuntimeError, ValueError, TimeoutError) as exc:
        print("error:", exc)
    except KeyboardInterrupt:
        print()
    finally:
        try:
            bridge.stop_keepalive.set()
            bridge.request("idle")
            print("motor released (idle)")
        except Exception:
            pass


if __name__ == "__main__":
    main()
