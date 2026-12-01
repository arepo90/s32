# S32K344 reference projects

Bare-metal projects for the NXP **FRDM-A-S32K344** board (ex S32K344MINI-EVB, 172 HDQFP, Cortex-M7) on Ubuntu 22.04,
built with CMake and arm-none-eabi-gcc, no IDE and no NXP RTD/SDK. Everything here was run on the real board.
Read this file before writing new code for the board. Start from the newest project, `s32k344_odrive_ctl`,
because its `board.c`, `can.c` and linker/startup files are the most complete.

## Projects

| Folder | What it does |
|---|---|
| `s32k344_blink` | RGB LED blinky. Smallest project: startup, linker script, boot header, flash script. |
| `s32k344_uart` | LPUART0 link to an ESP32-S3 (ping/pong) plus a console on LPUART6 (`/dev/ttyACM0`). |
| `esp32s3_uart` | ESP32-S3 sketch for the UART test. |
| `s32k344_can` | FlexCAN0 at 500 kbit/s against an ESP32-S3 + SN65HVD230 (loopback self test, then ping/pong). |
| `esp32s3_can` | ESP32-S3 sketch for the CAN test (TWAI driver, replies to 0x100 with 0x200). |
| `s32k344_odrive` | Listen-only CAN decoder for an ODrive-style actuator (heartbeat, encoder frames). |
| `s32k344_odrive_pos` | Fixed sequence of position moves sent over CAN. Needs `-DP0_TURNS=<pos>`. |
| `s32k344_odrive_ctl` | **Serial-to-CAN bridge**: text commands on the USB serial port become CAN commands. `scripts/motor.py` on the PC drives the motor in output degrees. |
| `s32k344_eth` | **Ethernet link to the laptop**: EMAC + KSZ8091 PHY driver, minimal ARP/ping/UDP stack, text commands on UDP port 5000 both ways. `scripts/eth.py --test` checks it. |

The projects share the same files (`src/board.c`, `src/can.c`, `src/startup.S`, `src/start.c`, `src/boot_header.c`,
`ld/s32k344.ld`, `cmake/arm-none-eabi.cmake`, `scripts/flash.sh`). They are copies, not a shared library:
copy a whole project folder, rename the project in `CMakeLists.txt` and `scripts/flash.sh` (`sed -i 's/old/new/g'`),
then change `src/main.c`.

## Build, flash, console

`build/` folders are generated and may be stale; delete the folder and run cmake again if it complains about a different source path.

```bash
cd <project>
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=cmake/arm-none-eabi.cmake     # add -DCMAKE_C_FLAGS=-DP0_TURNS=0.9744f for odrive_pos
cmake --build build
sh scripts/flash.sh                      # loads build/<project>.elf and starts it
python3 -c "import serial,time;s=serial.Serial('/dev/ttyACM0',115200,timeout=.5);t=time.time()
while time.time()-t<5: print(s.read(200).decode(errors='replace'),end='')"      # read the console
```

Needs: `cmake`, `gcc-arm-none-eabi` (10.3.1 here), `gdb-multiarch`, `python3-serial`, and **S32 Design Studio 3.6.12 installed
in `~/NXP/S32DS.3.6.12`**. The board's on-board debugger is a P&E probe. OpenOCD and pyOCD cannot talk to it, so
`flash.sh` starts S32DS's `pegdbserver_console` (device `NXP_S32K3xx_S32K344`, `-interface=USBMULTILINK -port=USB1`,
port 7224) and loads with gdb. The P&E server has no `monitor reset`, so `flash.sh` loads, sets `$pc=Reset_Handler`
and `$sp=0x20020000`, runs to `main`, then detaches. If the board is not on USB the server fails with
`E54431355`: plug the debug USB-C (J11) in. Normal USB serial: the board appears as `/dev/ttyACM0`
(the ESP32-S3 dev board's COM port was `/dev/ttyACM1`, check `ls /dev/ttyACM*`).

## Hardware facts

- Core runs from the reset clock **FIRC 48 MHz** (core 48, AIPS_PLAT 48, AIPS_SLOW 24 MHz); no PLL set up. Max is 160 MHz.
- LEDs, active high: red **PTA29**, green **PTA30**, blue **PTA31**.
- Console: LPUART6, TX **PTA16**, RX **PTA15**, 115200 8N1, goes through the on-board USB (`/dev/ttyACM0`), both directions.
- LPUART0: RX **PTA2**, TX **PTA3** (header pins), 3.3 V logic. Used to talk to an ESP32-S3 (GPIO17 to PTA2, GPIO18 to PTA3, common GND).
- CAN0: RX **PTA6**, TX **PTA7**, on-board **TJA1043** transceiver, connector **J15** pin 1 CANH, pin 2 CANL, pin 3 GND.
  The transceiver needs **EN = PTC21 (pin 85)** and **STB_N = PTC20 (pin 84)** driven high (normal mode). ERRN = PTA11
  reads low if sampled right after switching on, so wait. The board has about 120 ohm split termination on the bus already.
- Ethernet: EMAC in RMII mode to a **KSZ8091RNDIA** PHY (RJ45 **J7**; the driver scans MDIO addresses 0-31 for PHYID1 0x0022).
  MDC **PTD17** (alt 3), MDIO **PTD16** (alt 3, IMCR 803 = 2), TXD0 **PTB5** / TXD1 **PTB4** (alt 1), TX_EN **PTE9** (alt 6),
  50 MHz REF_CLK from the PHY into **PTC0** (IMCR 808 = 4), RXD0 **PTD9** / RXD1 **PTD8** (IMCR 806/807 = 3), CRS_DV **PTC15**
  (IMCR 804 = 2), RX_ER **PTC16** (IMCR 805 = 1), PHY reset **PTE21** (active low; the PHY already runs on its pull-up).
  The SABRE connector table in UM12406 swaps MDC/MDIO and lists RX_DV on PTC17: that is for J8 (not fitted), use the values above.
- The board makes 12 V (FS26 power chip) for the CAN/LIN transceivers; this is normal. J9 external JTAG needs JP11 removed.
- Schematic/user manual: NXP UM12406 (login-gated download; the user keeps a copy in `~/Downloads/UM12406.pdf`).

## Bare-metal gotchas (all of these cost time once)

- **Boot header:** the chip only boots if flash starts with the IVT at `0x00400000` (marker `0x5AA55AA5`, BCW=1, start
  address at offset 0x0C pointing to the vector table at `0x00402000`). See `src/boot_header.c`, `ld/s32k344.ld`.
- **ECC RAM:** SRAM (`0x20400000`, 272 KB), DTCM (`0x20000000`, 128 KB) and ITCM (`0`, 64 KB) must be written with 64-bit
  stores before use (`strd` loop in `src/startup.S`). Also disable the SWT0 watchdog and set `VTOR` (`src/start.c`).
- **No libc.** Linking uses `-nostdlib`. The compiler may turn an array initializer such as `char *a[4] = {0}` or a struct
  copy into `memset`/`memcpy`, which fails to link ("undefined reference to memset"). Initialize by hand, use unions
  for float bit casts, no printf (use `uart_put_uint`, a small fixed-point printer). Floats are soft-float (`-mfloat-abi=soft`, libgcc).
- **Peripheral clock gating:** enable the peripheral in MC_ME (`0x402DC000`, `PRTN1_COFB2_CLKEN` at +0x338, then
  `PRTN1_PCONF`=1, `PRTN1_PUPD`=1, write key `0x5AF0` then `0xA50F` to `CTL_KEY`). LPUART0 is bit 10, LPUART6 bit 16, FlexCAN0 bit 1
  (see `cofb2_enable()` in `board.c`). The FlexCAN protocol-engine clock also needs `MC_CGM MUX_3_DC_0` (`0x402D83C8`,
  enable bit 31) turned on, it is off at reset.
- **Pins:** SIUL2 at `0x40290000`. MSCR at +0x240+4n (OBE bit 21, IBE bit 19, SSS bits 2:0 = alternate function), input
  routing through IMCR at +0xA40 (CAN0 RX needs `IMCR(512)` = 2 and PTA6 as input). Pin index is `port*32+pin`. Use `pin_func`,
  `pin_imcr`, `gpio_write`, `gpio_read` in `board.c`.
- **FlexCAN RAM ECC:** after reset the *whole* FlexCAN RAM (`0x80..0xADF` and `0xC20..0x31FF` from the base `0x40304000`)
  must be zeroed while in freeze mode with `CTRL2.WRMFRZ` set. Skipping this makes the module freeze itself after the first frame
  (MCR shows FRZ|HALT|FRZACK and the timer stands still). `can.c` does this. Bit timing is 16 tq per bit from the 48 MHz clock.
- **EMAC:** set `DCM_GPR DCMRWF1` bit 7 (RMII) before the reset, ungate it in **partition 2** (`mc_me_enable(2, 1, 1)`,
  MC_ME `PRTN2_COFB1` bit 0), mux the REF_CLK pin, then switch `MC_CGM` muxes 7/8/9 (RX/TX/timestamp clocks, `0x402D84C0`
  + 0x40 each) to source `0x18` (EMAC_RMII_TX_CLK pad) divided by 2 = 25 MHz. Only then does `DMA_MODE.SWR` finish.
  With the MAC clocks fixed at 25 MHz only 100 Mbit/s works, so the driver advertises 100 only. Descriptors/buffers in SRAM
  (`.bss`); the data cache is off, a `dsb` before each tail-pointer write is enough. RX tail pointer = one past the ring
  (the DMA stops only on descriptors it does not own); TX tail = the next free descriptor. Ring length registers take count - 1.
- **LPUART:** an overrun stops the receiver until the flag is cleared; `uart_getc` clears it. `millis()` (SysTick) must be called at least every 300 ms.
- The ESP32 clamp diodes echo the S32 TX onto RX if the ESP32 is unpowered while wired: always power it.

## CAN driver API (`src/can.h`)

`can0_init(bitrate, loopback)` (0 = ok), `can0_send(id, data, len)` (11-bit IDs, one TX mailbox, non-blocking, replaces a pending frame),
`can0_tx_done()` (1 once acknowledged by anyone), `can0_recv(&id, data, &len)` (4 receive mailboxes, accept all IDs, round robin).
Bitrates that divide 48 MHz / 16 work (250k, 500k, 1M). No CAN FD, no extended IDs on transmit, no RTR yet.

## The actuator and the control bridge

- Actuator: **Steadywin GIM8108-48-D**, 24 V supply (about 22.3 V seen), **48:1** planetary gearbox (the `-48` in the name is the ratio, not volts), clone ODrive v3.11-4V board
  (`BL72.CyberBeast.cn`, firmware 0.5.14). USB 1209:0d32, works with `odrivetool` / python `odrive.find_any()`
  (only one program can hold its USB). CAN: **CANSimple, node ID 16, 500 kbit/s, 11-bit**, ID = `(16 << 5) | command`.
- Frames from the actuator: heartbeat `0x201` every 100 ms (axis error u32, axis state u8; byte 7 is a counter), encoder estimates `0x209`
  every 10 ms (position f32 turns, velocity f32 turns/s). Commands that work (little endian): `0x18` clear errors, `0x0F` set limits
  (vel f32, current f32), `0x11` trajectory vel, `0x12` trajectory accel+decel, `0x0B` controller mode (u32 control 3 = position,
  u32 input 5 = trapezoid trajectory), `0x0C` set input pos (f32 turns, i16, i16), `0x07` axis state (1 idle, 8 closed loop).
- **Units are motor-side turns**: 48 turns = 360 degrees at the output. The ODrive's own `gear_ratio` field says 8 and is wrong/unused;
  an earlier version of this repo trusted it and moved 6x too little. The user's previous system, **`~/RoboCorea`**, is the source of truth for how
  the motors are configured and commanded (`firmware/ESP/include/config.h` `ODRIVE_GEAR_Jx = 48`, `ODRIVE_DIR_Jx = -1`, node IDs J1 0x10, J2 0x11, J3 0x12;
  `firmware/ESP/lib/CANInterface/CANInterface.cpp` for the command sequence; `reference/odrive_config_GIM8108-48_24V_clean.txt` for the saved ODrive settings).
  Conversion used there and here: `motor_turns = zero + (output_deg / 360) * 48 * (-1)`, so **positive output degrees = negative motor turns**,
  with `zero` the position captured at enable. RoboCorea also uses these arm soft limits (output degrees): J1 -90..90, J2 0..180, J3 -200..0,
  and a software ramp of about 20 deg/s and 45 deg/s^2 for J1-J3. Factory limits are dangerous
  (current 40 A, trajectory 20 turns/s, 40 turns/s^2), so firmware always sends its own limits before enabling.
- How RoboCorea brings a joint up (same order as `enable` here): clear errors, request closed loop (axis state 8), wait for a heartbeat that reports state 8,
  capture the position as software zero, then send `SET_INPUT_POS`. It relies on the settings saved inside the ODrive (position control, trapezoid trajectory,
  node 0x10, 500 kbit/s), and re-closes the loop if the axis drops to idle. The bridge here sends its own safer limits instead.
- The actuator is factory calibrated. Motor and encoder calibration were re-run over USB (axis states 4 then 7) and not saved.
  `misconfigured` reads True and does not seem to matter.
- `s32k344_odrive_ctl` is the bridge: text lines over the board's USB serial (`ping`, `status`, `enable`, `pos <turns>`,
  `traj <vel> <accel>`, `range <turns>`, `idle`, `clear`; replies `ok ...` / `err ...`; unsolicited `! fault: ...`).
  `scripts/motor.py` is the PC side: `python3 scripts/motor.py` for a prompt, or `-c "enable; goto 30; goto 0; idle"`.
  Angles are output degrees from the position at `enable`, with RoboCorea's sign (positive degrees = negative motor turns). Safety: range limit (off by default: any angle is accepted; `range <deg>` in the script sets one), trajectory defaults 15 deg/s and 30 deg/s^2 (caps 30 deg/s, 75 deg/s^2; `speed`/`accel` in the script),
  a keepalive every 0.5 s (the board releases the motor after 3 s of silence), and automatic idle on axis error, lost heartbeat,
  leaving closed loop or unacknowledged CAN frames. Do not remove these when extending it.
- Bus wiring: board J15 CANH/CANL/GND to the actuator's CANH/CANL, **and join the grounds** (actuator GND is the XT30 GND pin).
  Exactly two 120 ohm terminators on a bus, at its two ends. Never connect the 24 V to anything on the S32 or ESP32.

## ESP32-S3 side (test partner)

ESP32-S3 dev board with two USB-C ports: **COM** (CH343 bridge, `/dev/ttyACM1`) is the one to use for flashing.
```bash
arduino-cli compile --upload -p /dev/ttyACM1 --fqbn esp32:esp32:esp32s3 esp32s3_can     # core esp32 3.3.7
```
CAN with an SN65HVD230 module: TX GPIO4, RX GPIO5, module 3.3 V and GND, CANH/CANL to J15. The module has a fixed 120 ohm terminator.
UART test: GPIO17 (TX) and GPIO18 (RX), Serial1 at 115200.

## Ethernet link and the laptop (`s32k344_eth`)

- Board **192.168.100.2**, MAC `02:00:53:32:34:34`, UDP port **5000**; laptop `enp2s0` **192.168.100.1/24** via the NetworkManager
  profile **`s32-board`** (static, `never-default`, no DNS, IPv6 off, autoconnect priority 20). Wi-Fi stays the internet route.
- Commands (one per datagram, one reply each): `ping`, `echo <bytes>`, `status`, `led <r|g|b> <0|1>`, `stream <hz>` (board sends
  `tel <seq> <ms>` unsolicited, 0 stops). `python3 scripts/eth.py` gives a prompt, `-c "status"` one-shot, `--test` the link test.
  Measured: ping 0.2 ms, 500 echoes of 1-1467 bytes with no loss, 100 Hz stream with no gaps.
- **Why the laptop lost internet before:** the old `Wired connection 1` profile is static 192.168.50.11 with gateway 192.168.50.1
  (the Wi-Fi subnet), and `/etc/NetworkManager/dispatcher.d/90-prefer-wired` (RoboCorea) runs `nmcli radio wifi off` whenever
  `enp2s0` comes up. `~/s32/tools/net/90-prefer-wired` is the patched copy that skips the `s32-board` profile; install with
  `sudo install -m 755 ~/s32/tools/net/90-prefer-wired /etc/NetworkManager/dispatcher.d/90-prefer-wired`.
  To use the RoboCorea wired network again: `nmcli con up "Wired connection 1"`.
- The firmware is polled (no interrupts) and single-buffered on transmit replies; ~1.2 ms average echo round trip at 48 MHz
  with byte copies. No TCP, no fragmentation, no UDP checksum on transmit (optional in IPv4; the Ethernet CRC covers the link).

## How to add something new

1. Copy the closest project folder, rename it (CMakeLists.txt and scripts/flash.sh), edit `src/main.c`.
2. New peripheral: find its base address and clock gate bit (MC_ME COFB bits), enable the clock in `board.c`, mux the pins with
   `pin_func`/`pin_imcr`, write register-level code like `can.c`. The Apache NuttX `arch/arm/src/s32k3xx` port is a good public register reference
   (NXP's own startup and linker files were not copied because of their licence).
3. Anything that moves hardware: keep limits in firmware, add a timeout that releases it, test with small moves first.
4. After each milestone, update this README.
