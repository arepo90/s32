/* CAN position test for an ODrive-style actuator (CANSimple, node 16, 500 kbit/s) driven from the S32K344.
 * ID = (node_id << 5) | command. Sequence, after a 6 s countdown:
 *   set limits and trajectory, set position control, hold P0, enter closed loop, then step through MOVES
 *   (relative to P0, in motor-side turns; the GIM8108-48 has a 48:1 gearbox, so 1 turn = 7.5 degrees at the output),
 *   and return to idle.
 * P0_TURNS is the shaft position read over USB just before flashing (build with -DP0_TURNS=0.9744f).
 * Safety: any axis error, a lost heartbeat or leaving closed loop sends the axis to idle and stops the program.
 * Console on LPUART6 (/dev/ttyACM0 at 115200). Blue LED while the motor is enabled, red after an abort. */

#include "board.h"
#include "can.h"

#define LOG LPUART6_BASE

#define BITRATE 500000u
#define NODE_ID 16u

#define CMD_HEARTBEAT       0x01u
#define CMD_SET_AXIS_STATE  0x07u
#define CMD_SET_CTRL_MODE   0x0Bu
#define CMD_SET_INPUT_POS   0x0Cu
#define CMD_SET_LIMITS      0x0Fu
#define CMD_SET_TRAJ_VEL    0x11u
#define CMD_SET_TRAJ_ACCEL  0x12u
#define CMD_CLEAR_ERRORS    0x18u

#define STATE_IDLE          1u
#define STATE_CLOSED_LOOP   8u
#define CONTROL_MODE_POS    3u
#define INPUT_MODE_TRAP     5u

#ifndef P0_TURNS
#error "build with -DP0_TURNS=<current shaft position in turns, as a float literal>"
#endif

/* Limits sent to the actuator, then the moves. The moves must stay within +-MAX_DELTA of P0. */
#define VEL_LIMIT      4.0f  /* turns/s */
#define CURRENT_LIMIT  12.0f /* A */
#define TRAJ_VEL       1.5f  /* turns/s */
#define TRAJ_ACCEL     3.0f  /* turns/s^2 */
#define MAX_DELTA      1.0f
#define HOLD_MS        6000u

static const float MOVES[] = { 1.0f, -1.0f, 0.5f, 0.0f };

#define PIN_CAN0_RX    6u
#define PIN_CAN0_TX    7u
#define PIN_CAN0_ERRN  11u
#define PIN_CAN0_STB   84u
#define PIN_CAN0_EN    85u

static uint32_t hb_state, hb_error, hb_last, hb_total;
static int tx_failures;

static void put_str(const char *s) { uart_puts(LOG, s); }
static void put_uint(uint32_t v) { uart_put_uint(LOG, v); }

static void put_hex(uint32_t v, int digits)
{
    put_str("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(LOG, "0123456789ABCDEF"[(v >> (4 * i)) & 0xFu]);
}

static void put_fixed3(float v)
{
    int32_t milli = (int32_t)(v * 1000.0f + (v < 0 ? -0.5f : 0.5f));
    uint32_t mag = milli < 0 ? (uint32_t)(-milli) : (uint32_t)milli;

    if (milli < 0)
        uart_putc(LOG, '-');
    put_uint(mag / 1000u);
    uart_putc(LOG, '.');
    uart_putc(LOG, (char)('0' + (mag / 100u) % 10u));
    uart_putc(LOG, (char)('0' + (mag / 10u) % 10u));
    uart_putc(LOG, (char)('0' + mag % 10u));
}

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void pack_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void pack_f(uint8_t *p, float f)
{
    union { uint32_t u; float f; } conv = { 0 };

    conv.f = f;
    pack_u32(p, conv.u);
}

static void poll(void)
{
    uint32_t id;
    uint8_t data[8], len;

    while (can0_recv(&id, data, &len)) {
        if (id == ((NODE_ID << 5) | CMD_HEARTBEAT) && len >= 5) {
            hb_error = le32(data);
            hb_state = data[4];
            hb_last = millis();
            hb_total++;
        }
    }
}

/* Send one command frame and wait up to 20 ms for it to be acknowledged */
static void send(uint32_t cmd, const uint8_t *data, uint8_t len)
{
    can0_send((NODE_ID << 5) | cmd, data, len);
    uint32_t t = millis();
    while (!can0_tx_done() && millis() - t < 20u)
        poll();
    if (!can0_tx_done())
        tx_failures++;
}

static void set_state(uint32_t state)
{
    uint8_t d[4];

    pack_u32(d, state);
    send(CMD_SET_AXIS_STATE, d, 4);
}

static void send_pos(float pos)
{
    uint8_t d[8] = { 0 };

    pack_f(d, pos);
    send(CMD_SET_INPUT_POS, d, 8);
}

static void abort_now(const char *why)
{
    for (int i = 0; i < 3; i++)
        set_state(STATE_IDLE);
    led_set(LED_BLUE, 0);
    led_set(LED_RED, 1);
    put_str("ABORT: ");
    put_str(why);
    put_str(", axis sent to idle\r\n");
    for (;;)
        ;
}

static void report(const char *tag)
{
    put_str(tag);
    put_str(": axis state ");
    put_uint(hb_state);
    put_str(", error ");
    put_hex(hb_error, 8);
    put_str(", heartbeats ");
    put_uint(hb_total);
    put_str(", tx not acked ");
    put_uint((uint32_t)tx_failures);
    put_str("\r\n");
}

/* Wait while keeping the receive mailboxes drained; when armed, supervise the actuator. */
static void wait_ms(uint32_t ms, int armed)
{
    uint32_t end = millis() + ms;

    while ((int32_t)(millis() - end) < 0) {
        poll();
        if (armed) {
            if (hb_error)
                abort_now("axis error");
            if (millis() - hb_last > 500u)
                abort_now("heartbeat lost");
            if (hb_state != STATE_CLOSED_LOOP)
                abort_now("left closed loop");
        }
        if (tx_failures > 3)
            abort_now("frames not acknowledged");
    }
}

int main(void)
{
    board_init();

    put_str("\r\nS32K344 CAN position test, node ");
    put_uint(NODE_ID);
    put_str(", P0 ");
    put_fixed3(P0_TURNS);
    put_str(" turns\r\n");

    gpio_write(PIN_CAN0_STB, 1);
    pin_func(PIN_CAN0_STB, 0, 1);
    gpio_write(PIN_CAN0_EN, 1);
    pin_func(PIN_CAN0_EN, 0, 1);
    pin_func(PIN_CAN0_ERRN, 0, 0);
    pin_func(PIN_CAN0_RX, 0, 0);
    pin_imcr(0, 2);
    pin_func(PIN_CAN0_TX, 4, 1);

    if (can0_init(BITRATE, 0) != 0) {
        put_str("CAN init failed\r\n");
        led_set(LED_RED, 1);
        for (;;)
            ;
    }

    for (int s = 6; s > 0; s--) {
        put_str("starting in ");
        put_uint((uint32_t)s);
        put_str(" s\r\n");
        wait_ms(1000, 0);
    }

    /* the actuator must be alive and idle before anything is sent */
    wait_ms(300, 0);
    if (millis() - hb_last > 500u || hb_total == 0)
        abort_now("no heartbeat from the actuator");
    report("before");
    if (hb_state != STATE_IDLE)
        abort_now("axis is not idle");

    uint8_t d[8];

    send(CMD_CLEAR_ERRORS, d, 0);

    pack_f(d, VEL_LIMIT);
    pack_f(d + 4, CURRENT_LIMIT);
    send(CMD_SET_LIMITS, d, 8);

    pack_f(d, TRAJ_VEL);
    send(CMD_SET_TRAJ_VEL, d, 4);

    pack_f(d, TRAJ_ACCEL);
    pack_f(d + 4, TRAJ_ACCEL);
    send(CMD_SET_TRAJ_ACCEL, d, 8);

    pack_u32(d, CONTROL_MODE_POS);
    pack_u32(d + 4, INPUT_MODE_TRAP);
    send(CMD_SET_CTRL_MODE, d, 8);

    send_pos(P0_TURNS); /* hold the present position so entering closed loop causes no jump */
    wait_ms(200, 0);
    report("configured");
    if (hb_error || tx_failures)
        abort_now("setup failed");

    set_state(STATE_CLOSED_LOOP);
    wait_ms(1000, 0);
    report("closed loop requested");
    if (hb_state != STATE_CLOSED_LOOP || hb_error)
        abort_now("did not enter closed loop");
    led_set(LED_BLUE, 1);

    for (unsigned i = 0; i < sizeof MOVES / sizeof MOVES[0]; i++) {
        float delta = MOVES[i];

        if (delta > MAX_DELTA || delta < -MAX_DELTA)
            abort_now("move out of range");
        put_str("move to P0 ");
        if (delta >= 0)
            put_str("+");
        put_fixed3(delta);
        put_str(" turns\r\n");
        send_pos(P0_TURNS + delta);
        for (unsigned s = 0; s < HOLD_MS / 1000u; s++) {
            wait_ms(1000, 1);
            report("  ");
        }
    }

    set_state(STATE_IDLE);
    wait_ms(500, 0);
    led_set(LED_BLUE, 0);
    report("done, idle");
    led_set(LED_GREEN, 1);
    for (;;)
        poll();
}
