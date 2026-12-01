#!/usr/bin/env python3
"""PC side of the s32k344_eth UDP link (board 192.168.100.2:5000, laptop 192.168.100.1).

  python3 scripts/eth.py                 interactive prompt; datagrams from the board are printed as they arrive
  python3 scripts/eth.py -c "status"     one or more commands separated by ';'
  python3 scripts/eth.py --test          two-way link test: ping, echo integrity and round-trip time, LED, board-initiated stream
"""
import argparse
import os
import random
import socket
import sys
import threading
import time

BOARD = ("192.168.100.2", 5000)


def open_socket(timeout):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    return s


def drain(s):
    timeout = s.gettimeout()
    s.setblocking(False)
    try:
        while True:
            s.recv(2048)
    except BlockingIOError:
        pass
    finally:
        s.settimeout(timeout)


def request(s, msg, retries=3):
    """Send one command and return the reply that is not stream telemetry, or None."""
    if isinstance(msg, str):
        msg = msg.encode()
    for _ in range(retries):
        s.sendto(msg, BOARD)
        deadline = time.monotonic() + s.gettimeout()
        while time.monotonic() < deadline:
            try:
                data, _ = s.recvfrom(2048)
            except socket.timeout:
                break
            if not data.startswith(b"tel "):
                return data
    return None


def run_test(s):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")

    drain(s)
    reply = request(s, "stream 0")
    check("board answers (stream 0)", reply is not None and reply.startswith(b"ok"), repr(reply))
    if reply is None:
        print("no reply: is the cable in, the board flashed, and enp2s0 at 192.168.100.1? (nmcli con up s32-board)")
        return False

    check("ping -> pong", request(s, "ping") == b"pong")
    print("      " + (request(s, "status") or b"<no status>").decode(errors="replace"))

    # PC -> board -> PC integrity and round-trip time
    rng = random.Random(1)
    rtts, bad, lost = [], 0, 0
    sizes = [1, 2, 63, 64, 512, 1000, 1400, 1467] + [rng.randint(1, 1467) for _ in range(492)]
    for n in sizes:
        payload = bytes(rng.getrandbits(8) for _ in range(n))
        t0 = time.perf_counter()
        reply = request(s, b"echo " + payload, retries=1)
        if reply is None:
            lost += 1
        elif reply != payload:
            bad += 1
        else:
            rtts.append((time.perf_counter() - t0) * 1000)
    rtts.sort()
    stats = ""
    if rtts:
        stats = (f"rtt ms min {rtts[0]:.3f} avg {sum(rtts) / len(rtts):.3f} "
                 f"p99 {rtts[int(len(rtts) * 0.99) - 1]:.3f} max {rtts[-1]:.3f}")
    check(f"echo {len(sizes)} datagrams of 1..1467 bytes", bad == 0 and lost == 0, f"lost {lost} corrupt {bad}  {stats}")

    check("led b 1", request(s, "led b 1") == b"ok")
    time.sleep(0.3)
    check("led b 0", request(s, "led b 0") == b"ok")
    check("bad command rejected", (request(s, "bogus") or b"").startswith(b"err"))

    # board -> PC: unsolicited telemetry stream
    hz, secs = 100, 3.0
    check(f"stream {hz}", request(s, f"stream {hz}") == f"ok stream {hz}".encode())
    seqs, t_end = [], time.monotonic() + secs
    while time.monotonic() < t_end:
        try:
            data, _ = s.recvfrom(2048)
        except socket.timeout:
            continue
        if data.startswith(b"tel "):
            seqs.append(int(data.split()[1]))
    request(s, "stream 0")
    gaps = sum(1 for a, b in zip(seqs, seqs[1:]) if b != a + 1)
    expected = hz * secs
    check(f"stream received {len(seqs)} of ~{expected:.0f} in {secs:.0f} s",
          len(seqs) >= 0.95 * expected and gaps == 0, f"sequence gaps {gaps}")
    print("      " + (request(s, "status") or b"<no status>").decode(errors="replace"))
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok


def interactive(s):
    stop = False

    def reader():
        while not stop:
            try:
                data, _ = s.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            print(f"\r< {data.decode(errors='replace')}\n> ", end="", flush=True)

    threading.Thread(target=reader, daemon=True).start()
    print(f"talking to {BOARD[0]}:{BOARD[1]}; commands: ping, status, echo <text>, led <r|g|b> <0|1>, stream <hz>; Ctrl-D quits")
    try:
        while True:
            line = input("> ").strip()
            if line:
                s.sendto(line.encode(), BOARD)
    except (EOFError, KeyboardInterrupt):
        print()
    stop = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--commands", help="commands separated by ';'")
    ap.add_argument("--test", action="store_true", help="run the two-way link test")
    ap.add_argument("--host", default=BOARD[0])
    args = ap.parse_args()
    BOARD_HOST = args.host
    globals()["BOARD"] = (BOARD_HOST, BOARD[1])

    if args.test:
        sys.exit(0 if run_test(open_socket(0.3)) else 1)
    s = open_socket(0.5)
    if args.commands:
        for cmd in filter(None, (c.strip() for c in args.commands.split(";"))):
            reply = request(s, cmd)
            print(f"{cmd} -> {reply.decode(errors='replace') if reply is not None else '<no reply>'}")
        return
    interactive(s)


if __name__ == "__main__":
    main()
