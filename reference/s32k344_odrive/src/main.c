/* Listen-only CAN test against an ODrive-style actuator (CANSimple protocol, node 16, 500 kbit/s).
 * Nothing is transmitted except the hardware acknowledge bit, so the actuator cannot be commanded.
 * CANSimple ID = (node_id << 5) | command. Frames decoded here:
 *   0x01 heartbeat:         bytes 0-3 axis error (u32), byte 4 axis state
 *   0x09 encoder estimates: bytes 0-3 position (float, turns), bytes 4-7 velocity (float, turns/s)
 * Once per second the console (LPUART6, /dev/ttyACM0 at 115200) gets a summary line. LEDs: green flashes per
 * heartbeat, red when no frame from the actuator arrived for more than a second. */

#include "board.h"
#include "can.h"

#define LOG LPUART6_BASE

#define BITRATE     500000u
#define NODE_ID     16u
#define CMD_HEARTBEAT 0x01u
#define CMD_ENCODER   0x09u

#define PIN_CAN0_RX    6u
#define PIN_CAN0_TX    7u
#define PIN_CAN0_ERRN  11u
#define PIN_CAN0_STB   84u
#define PIN_CAN0_EN    85u

static void put_str(const char *s) { uart_puts(LOG, s); }
static void put_uint(uint32_t v) { uart_put_uint(LOG, v); }

static void put_hex(uint32_t v, int digits)
{
    put_str("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(LOG, "0123456789ABCDEF"[(v >> (4 * i)) & 0xFu]);
}

/* float printed with three decimals, no printf */
static void put_fixed3(float v)
{
    if (v != v) { /* NaN */
        put_str("nan");
        return;
    }
    if (v > 1000000.0f)
        v = 1000000.0f;
    if (v < -1000000.0f)
        v = -1000000.0f;

    int32_t milli = (int32_t)(v * 1000.0f + (v < 0 ? -0.5f : 0.5f));
    uint32_t mag;

    if (milli < 0) {
        uart_putc(LOG, '-');
        mag = (uint32_t)(-milli);
    } else {
        mag = (uint32_t)milli;
    }
    put_uint(mag / 1000u);
    uart_putc(LOG, '.');
    uint32_t frac = mag % 1000u;
    uart_putc(LOG, (char)('0' + frac / 100u));
    uart_putc(LOG, (char)('0' + (frac / 10u) % 10u));
    uart_putc(LOG, (char)('0' + frac % 10u));
}

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float le_float(const uint8_t *p)
{
    union { uint32_t u; float f; } conv = { le32(p) };

    return conv.f;
}

int main(void)
{
    board_init();

    put_str("\r\nS32K344 listen-only CAN, ODrive node ");
    put_uint(NODE_ID);
    put_str(", ");
    put_uint(BITRATE / 1000u);
    put_str(" kbit/s\r\n");

    gpio_write(PIN_CAN0_STB, 1);
    pin_func(PIN_CAN0_STB, 0, 1);
    gpio_write(PIN_CAN0_EN, 1);
    pin_func(PIN_CAN0_EN, 0, 1);
    pin_func(PIN_CAN0_ERRN, 0, 0);

    pin_func(PIN_CAN0_RX, 0, 0);
    pin_imcr(0, 2);
    pin_func(PIN_CAN0_TX, 4, 1);

    int r = can0_init(BITRATE, 0);
    if (r != 0) {
        put_str("CAN init failed at stage ");
        put_uint((uint32_t)-r);
        put_str("\r\n");
        led_set(LED_RED, 1);
        for (;;)
            ;
    }

    uint32_t hb = 0, enc = 0, other = 0, last_other_id = 0;
    uint32_t axis_error = 0, axis_state = 0;
    float pos = 0, vel = 0;
    uint8_t raw_enc[8] = {0}, raw_hb[8] = {0};
    uint32_t last_actuator_frame = millis();
    uint32_t next_report = millis() + 1000u, green_off = 0;

    for (;;) {
        uint32_t id, now = millis();
        uint8_t data[8], len;

        while (can0_recv(&id, data, &len)) {
            if ((id >> 5) != NODE_ID) {
                other++;
                last_other_id = id;
                continue;
            }
            last_actuator_frame = now;
            switch (id & 0x1Fu) {
            case CMD_HEARTBEAT:
                if (len >= 5) {
                    hb++;
                    for (int i = 0; i < 8; i++) raw_hb[i] = i < len ? data[i] : 0;
                    axis_error = le32(data);
                    axis_state = data[4];
                    led_set(LED_GREEN, 1);
                    green_off = now + 30u;
                }
                break;
            case CMD_ENCODER:
                if (len == 8) {
                    enc++;
                    for (int i = 0; i < 8; i++) raw_enc[i] = data[i];
                    pos = le_float(data);
                    vel = le_float(data + 4);
                }
                break;
            default:
                other++;
                last_other_id = id;
                break;
            }
        }

        if (green_off && (int32_t)(now - green_off) >= 0) {
            led_set(LED_GREEN, 0);
            green_off = 0;
        }
        led_set(LED_RED, (now - last_actuator_frame) > 1000u);

        if ((int32_t)(now - next_report) >= 0) {
            next_report += 1000u;
            put_str("heartbeats ");
            put_uint(hb);
            put_str(", encoder frames ");
            put_uint(enc);
            put_str(", other ");
            put_uint(other);
            if (other) {
                put_str(" (last ");
                put_hex(last_other_id, 3);
                put_str(")");
            }
            put_str(" | axis state ");
            put_uint(axis_state);
            put_str(", error ");
            put_hex(axis_error, 8);
            put_str(", pos ");
            put_fixed3(pos);
            put_str(" turns, vel ");
            put_fixed3(vel);
            put_str(" turns/s | raw enc ");
            for (int i = 0; i < 8; i++) { put_hex(raw_enc[i], 2); uart_putc(LOG, ' '); }
            put_str("hb ");
            for (int i = 0; i < 8; i++) { put_hex(raw_hb[i], 2); uart_putc(LOG, ' '); }
            put_str("| ESR1 ");
            put_hex(can0_esr1(), 8);
            put_str(", ECR ");
            put_hex(can0_ecr(), 8);
            put_str("\r\n");
            hb = enc = other = 0;
        }
    }
}
