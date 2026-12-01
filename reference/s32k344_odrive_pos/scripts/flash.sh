#!/bin/sh
# Flash build/s32k344_odrive_pos.elf through the board's onboard P&E probe and start it running.
# Needs S32 Design Studio (for pegdbserver_console) and gdb-multiarch.
set -eu

ELF="${1:-$(dirname "$0")/../build/s32k344_odrive_pos.elf}"
PEDIR=$(ls -d "$HOME"/NXP/S32DS.*/eclipse/plugins/com.pemicro.debug.gdbjtag.pne_*/lin | tail -n 1)
PORT=7224

"$PEDIR/pegdbserver_console" -startserver -device=NXP_S32K3xx_S32K344 \
    -interface=USBMULTILINK -port=USB1 -serverport=$PORT >/tmp/pegdbserver.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

# wait for the server to finish connecting to the chip
for _ in $(seq 1 30); do
    grep -q "All Servers Running" /tmp/pegdbserver.log 2>/dev/null && break
    sleep 1
done
grep -q "All Servers Running" /tmp/pegdbserver.log || { echo "P&E server failed, see /tmp/pegdbserver.log"; exit 1; }

# The server has no "monitor reset": load, point the core at Reset_Handler, run to main, detach so it keeps running.
gdb-multiarch -q -batch -nx "$ELF" \
    -ex "set pagination off" \
    -ex "target remote :$PORT" \
    -ex "load" \
    -ex 'set $pc = Reset_Handler' \
    -ex 'set $sp = 0x20020000' \
    -ex "tbreak main" \
    -ex "continue" \
    -ex "detach"
