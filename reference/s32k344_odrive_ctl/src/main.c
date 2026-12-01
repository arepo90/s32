/* Serial-to-CAN bridge for an ODrive-style actuator (CANSimple, node 16, 500 kbit/s).
 * The PC talks to this board over the on-board USB serial port (LPUART6, /dev/ttyACM0, 115200 8N1) with text lines;
 * the board turns them into CAN frames and reports the actuator's position and state. Units are motor-side turns
 * (the GIM8108-48 has a 48:1 gearbox, so 1 turn = 7.5 degrees at the output); scripts/motor.py converts to degrees
 * with RoboCorea's sign convention: positive output degrees = negative motor turns.
 *
 * Commands (one per line, answered by one line "ok ..." or "err ..."; lines starting with "!" are unsolicited):
 *   ping                       keepalive; while the motor is enabled a line must arrive at least every 3 s
 *   status                     one line with state, error, position, velocity and ages of the feedback
 *   enable                     send limits, hold the present position, enter closed loop (needs idle axis and feedback)
 *   pos <turns>                absolute target in motor turns, must lie within +-range of the position at enable
 *   traj <vel> <accel>         trajectory limits in turns/s and turns/s^2 (capped below)
 *   range <turns>              allowed distance from the position at enable (default effectively unlimited)
 *   idle                       release the motor
 *   clear                      clear errors on the actuator
 * Safety: an axis error, lost heartbeat, leaving closed loop, a silent host (3 s) or failing CAN sends the axis to idle. */

#include "board.h"
#include "can.h"

#define LOG LPUART6_BASE

#define BITRATE 500000u
#define NODE_ID 16u

#define CMD_HEARTBEAT       0x01u
#define CMD_ENCODER         0x09u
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

#define VEL_LIMIT        5.0f  /* turns/s, sent to the actuator at every enable; must stay above TRAJ_VEL_MAX */
#define CURRENT_LIMIT    12.0f /* A */
#define TRAJ_VEL_MAX     4.0f  /* 30 deg/s at the output */
#define TRAJ_ACCEL_MAX   10.0f /* 75 deg/s^2 at the output */
#define RANGE_DEFAULT    10000.0f  /* effectively unlimited (about 75000 deg at the output); `range` sets a real limit */
#define RANGE_MAX        100000.0f
#define HOST_TIMEOUT_MS  3000u
#define FEEDBACK_MAX_AGE 200u

#define PIN_CAN0_RX    6u
#define PIN_CAN0_TX    7u
#define PIN_CAN0_ERRN  11u
#define PIN_CAN0_STB   84u
#define PIN_CAN0_EN    85u

static uint32_t hb_state, hb_error, hb_last, hb_total;
static float enc_pos, enc_vel;
static uint32_t enc_last;
static int enc_valid;

static int enabled;
static float origin, range = RANGE_DEFAULT;
static float traj_vel = 2.0f, traj_accel = 4.0f; /* 15 deg/s and 30 deg/s^2 at the output */
static uint32_t last_host;
static int tx_failures;

static void put_str(const char *s) { uart_puts(LOG, s); }
static void put_uint(uint32_t v) { uart_put_uint(LOG, v); }

static void put_hex(uint32_t v, int digits)
{
    put_str("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(LOG, "0123456789ABCDEF"[(v >> (4 * i)) & 0xFu]);
}

/* float with four decimals, no printf */
static void put_fixed(float v)
{
    if (v > 100000.0f)
        v = 100000.0f;
    if (v < -100000.0f)
        v = -100000.0f;

    int32_t scaled = (int32_t)(v * 10000.0f + (v < 0 ? -0.5f : 0.5f));
    uint32_t mag = scaled < 0 ? (uint32_t)(-scaled) : (uint32_t)scaled;

    if (scaled < 0)
        uart_putc(LOG, '-');
    put_uint(mag / 10000u);
    uart_putc(LOG, '.');
    uart_putc(LOG, (char)('0' + (mag / 1000u) % 10u));
    uart_putc(LOG, (char)('0' + (mag / 100u) % 10u));
    uart_putc(LOG, (char)('0' + (mag / 10u) % 10u));
    uart_putc(LOG, (char)('0' + mag % 10u));
}

static int parse_float(const char *s, float *out)
{
    int neg = 0;
    float v = 0.0f;

    if (*s == '-') {
        neg = 1;
        s++;
    } else if (*s == '+') {
        s++;
    }
    if (!((*s >= '0' && *s <= '9') || *s == '.'))
        return 0;
    while (*s >= '0' && *s <= '9')
        v = v * 10.0f + (float)(*s++ - '0');
    if (*s == '.') {
        float scale = 0.1f;

        s++;
        while (*s >= '0' && *s <= '9') {
            v += (float)(*s++ - '0') * scale;
            scale *= 0.1f;
        }
    }
    if (*s)
        return 0;
    *out = neg ? -v : v;
    return 1;
}

static int str_eq(const char *a, const char *b)
{
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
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

static float le_float(const uint8_t *p)
{
    union { uint32_t u; float f; } conv = { le32(p) };

    return conv.f;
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
        } else if (id == ((NODE_ID << 5) | CMD_ENCODER) && len == 8) {
            enc_pos = le_float(data);
            enc_vel = le_float(data + 4);
            enc_last = millis();
            enc_valid = 1;
        }
    }
}

/* Send one command frame and wait up to 20 ms for the acknowledge */
static void send(uint32_t cmd, const uint8_t *data, uint8_t len)
{
    can0_send((NODE_ID << 5) | cmd, data, len);
    uint32_t t = millis();
    while (!can0_tx_done() && millis() - t < 20u)
        poll();
    if (can0_tx_done())
        tx_failures = 0;
    else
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

static void send_traj(void)
{
    uint8_t d[8];

    pack_f(d, traj_vel);
    send(CMD_SET_TRAJ_VEL, d, 4);
    pack_f(d, traj_accel);
    pack_f(d + 4, traj_accel);
    send(CMD_SET_TRAJ_ACCEL, d, 8);
}

static int feedback_fresh(void) { return enc_valid && millis() - enc_last < FEEDBACK_MAX_AGE; }

static void wait_ms(uint32_t ms)
{
    uint32_t end = millis() + ms;

    while ((int32_t)(millis() - end) < 0)
        poll();
}

static void release(void)
{
    enabled = 0;
    led_set(LED_BLUE, 0);
    for (int i = 0; i < 3; i++)
        set_state(STATE_IDLE);
}

static void fault(const char *why)
{
    release();
    led_set(LED_RED, 1);
    led_set(LED_GREEN, 0);
    put_str("! fault: ");
    put_str(why);
    put_str(", axis sent to idle\n");
}

static void cmd_status(void)
{
    uint32_t now = millis();

    put_str("ok status state=");
    put_uint(hb_state);
    put_str(" err=");
    put_hex(hb_error, 8);
    put_str(" pos=");
    put_fixed(enc_pos);
    put_str(" vel=");
    put_fixed(enc_vel);
    put_str(" enc_age=");
    put_uint(enc_valid ? now - enc_last : 99999u);
    put_str(" hb_age=");
    put_uint(hb_total ? now - hb_last : 99999u);
    put_str(" enabled=");
    put_uint((uint32_t)enabled);
    put_str(" origin=");
    put_fixed(origin);
    put_str(" range=");
    put_fixed(range);
    put_str(" traj=");
    put_fixed(traj_vel);
    put_str(",");
    put_fixed(traj_accel);
    put_str("\n");
}

static void cmd_enable(void)
{
    uint8_t d[8];

    if (enabled) {
        put_str("err already enabled\n");
        return;
    }
    if (!hb_total || millis() - hb_last > 500u) {
        put_str("err no heartbeat from the actuator\n");
        return;
    }
    if (!feedback_fresh()) {
        put_str("err no position feedback\n");
        return;
    }
    if (hb_state != STATE_IDLE) {
        put_str("err axis is not idle\n");
        return;
    }

    send(CMD_CLEAR_ERRORS, d, 0);
    pack_f(d, VEL_LIMIT);
    pack_f(d + 4, CURRENT_LIMIT);
    send(CMD_SET_LIMITS, d, 8);
    send_traj();
    pack_u32(d, CONTROL_MODE_POS);
    pack_u32(d + 4, INPUT_MODE_TRAP);
    send(CMD_SET_CTRL_MODE, d, 8);

    wait_ms(60);
    float p = enc_pos;

    send_pos(p); /* hold the present position so entering closed loop causes no jump */
    wait_ms(100);
    if (hb_error || tx_failures) {
        put_str("err setup failed (axis error or CAN frames not acknowledged)\n");
        return;
    }

    set_state(STATE_CLOSED_LOOP);
    uint32_t t = millis();
    while (hb_state != STATE_CLOSED_LOOP && millis() - t < 1000u)
        poll();
    if (hb_state != STATE_CLOSED_LOOP || hb_error) {
        set_state(STATE_IDLE);
        put_str("err did not enter closed loop\n");
        return;
    }

    origin = p;
    enabled = 1;
    last_host = millis();
    led_set(LED_RED, 0);
    led_set(LED_GREEN, 0);
    led_set(LED_BLUE, 1);
    put_str("ok enabled origin=");
    put_fixed(origin);
    put_str(" range=");
    put_fixed(range);
    put_str("\n");
}

static void cmd_pos(const char *arg)
{
    float target;

    if (!enabled) {
        put_str("err not enabled\n");
    } else if (!arg || !parse_float(arg, &target)) {
        put_str("err usage: pos <turns>\n");
    } else if (target > origin + range || target < origin - range) {
        put_str("err target outside the allowed range\n");
    } else {
        send_pos(target);
        if (tx_failures)
            put_str("err CAN frame not acknowledged\n");
        else
            put_str("ok\n");
    }
}

static void cmd_traj(const char *a, const char *b)
{
    float v, acc;

    if (!a || !b || !parse_float(a, &v) || !parse_float(b, &acc) || v <= 0.0f || acc <= 0.0f) {
        put_str("err usage: traj <vel turns/s> <accel turns/s^2>\n");
        return;
    }
    traj_vel = v > TRAJ_VEL_MAX ? TRAJ_VEL_MAX : v;
    traj_accel = acc > TRAJ_ACCEL_MAX ? TRAJ_ACCEL_MAX : acc;
    if (enabled)
        send_traj();
    put_str("ok traj=");
    put_fixed(traj_vel);
    put_str(",");
    put_fixed(traj_accel);
    put_str("\n");
}

static void cmd_range(const char *arg)
{
    float r;

    if (!arg || !parse_float(arg, &r) || r <= 0.0f) {
        put_str("err usage: range <turns>\n");
        return;
    }
    range = r > RANGE_MAX ? RANGE_MAX : r;
    put_str("ok range=");
    put_fixed(range);
    put_str("\n");
}

static void handle_line(char *line)
{
    char *argv[4];
    int argc = 0;

    for (int i = 0; i < 4; i++)
        argv[i] = 0;
    last_host = millis();
    while (*line && argc < 4) {
        while (*line == ' ')
            *line++ = 0;
        if (!*line)
            break;
        argv[argc++] = line;
        while (*line && *line != ' ')
            line++;
    }
    if (!argc)
        return;

    if (str_eq(argv[0], "ping")) {
        put_str("ok\n");
    } else if (str_eq(argv[0], "status")) {
        cmd_status();
    } else if (str_eq(argv[0], "enable")) {
        cmd_enable();
    } else if (str_eq(argv[0], "pos")) {
        cmd_pos(argv[1]);
    } else if (str_eq(argv[0], "traj")) {
        cmd_traj(argv[1], argv[2]);
    } else if (str_eq(argv[0], "range")) {
        cmd_range(argv[1]);
    } else if (str_eq(argv[0], "idle")) {
        release();
        put_str("ok idle\n");
    } else if (str_eq(argv[0], "clear")) {
        uint8_t d[1];

        send(CMD_CLEAR_ERRORS, d, 0);
        put_str("ok\n");
    } else {
        put_str("err unknown command\n");
    }
}

int main(void)
{
    board_init();

    gpio_write(PIN_CAN0_STB, 1);
    pin_func(PIN_CAN0_STB, 0, 1);
    gpio_write(PIN_CAN0_EN, 1);
    pin_func(PIN_CAN0_EN, 0, 1);
    pin_func(PIN_CAN0_ERRN, 0, 0);
    pin_func(PIN_CAN0_RX, 0, 0);
    pin_imcr(0, 2);
    pin_func(PIN_CAN0_TX, 4, 1);

    if (can0_init(BITRATE, 0) != 0) {
        put_str("! CAN init failed\n");
        led_set(LED_RED, 1);
        for (;;)
            ;
    }

    put_str("ready, node ");
    put_uint(NODE_ID);
    put_str(", type commands, see the header of main.c\n");
    led_set(LED_GREEN, 1);

    char line[48];
    unsigned n = 0;
    int overflow = 0;

    for (;;) {
        poll();

        if (enabled) {
            if (hb_error)
                fault("axis error");
            else if (millis() - hb_last > 500u)
                fault("heartbeat lost");
            else if (hb_state != STATE_CLOSED_LOOP)
                fault("axis left closed loop");
            else if (tx_failures > 3)
                fault("CAN frames not acknowledged");
            else if (millis() - last_host > HOST_TIMEOUT_MS)
                fault("host stopped sending keepalives");
        }

        int c = uart_getc(LOG);

        if (c < 0)
            continue;
        if (c == '\n' || c == '\r') {
            if (overflow)
                put_str("err line too long\n");
            else if (n) {
                line[n] = 0;
                handle_line(line);
            }
            n = 0;
            overflow = 0;
        } else if (n < sizeof line - 1) {
            line[n++] = (char)c;
        } else {
            overflow = 1;
        }
    }
}
