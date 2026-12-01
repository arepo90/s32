/* CAN test between the S32K344 (FlexCAN0 -> on-board TJA1043 -> J15) and an ESP32-S3 with an SN65HVD230.
 * 1. internal loopback self test of the controller, no bus involved
 * 2. every second: send ID 0x100 (counter + "S32K"), expect ID 0x200 back with the same counter
 * Logs on LPUART6 (/dev/ttyACM0 at 115200). LEDs: blue blinks per frame sent, green flashes on a reply,
 * red stays on after 3 missed replies. */

#include "board.h"
#include "can.h"

#define LOG LPUART6_BASE

#define BITRATE        500000u
#define PERIOD_MS      1000u
#define REPLY_WAIT_MS  250u
#define MAX_MISSES     3u
#define ID_REQUEST     0x100u
#define ID_REPLY       0x200u

#define PIN_CAN0_RX    6u  /* PTA6 */
#define PIN_CAN0_TX    7u  /* PTA7 */
#define PIN_CAN0_ERRN  11u /* PTA11, low when the transceiver reports a fault */
#define PIN_CAN0_STB   84u /* PTC20, TJA1043 STB_N */
#define PIN_CAN0_EN    85u /* PTC21, TJA1043 EN */

static void put_str(const char *s) { uart_puts(LOG, s); }
static void put_uint(uint32_t v) { uart_put_uint(LOG, v); }

static void put_hex(uint32_t v, int digits)
{
    put_str("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(LOG, "0123456789ABCDEF"[(v >> (4 * i)) & 0xFu]);
}

static void self_test(void)
{
    int r = can0_init(BITRATE, 1);

    put_str("loopback self test: ");
    if (r != 0) {
        put_str("init failed at stage ");
        put_uint((uint32_t)-r);
        put_str("\r\n");
        return;
    }

    const uint8_t tx[4] = { 0xDE, 0xAD, 0xBE, 0xEF };
    uint8_t rx[8];
    uint8_t len = 0;
    uint32_t id = 0;
    int got = 0;

    can0_send(0x123, tx, 4);
    uint32_t start = millis();
    while (!got && millis() - start < 50u)
        got = can0_recv(&id, rx, &len);

    if (got && id == 0x123u && len == 4 && rx[0] == 0xDE && rx[1] == 0xAD && rx[2] == 0xBE && rx[3] == 0xEF)
        put_str("PASS\r\n");
    else
        put_str("FAIL (no matching frame)\r\n");
}

int main(void)
{
    uint32_t seq = 0, misses = 0, next_send, green_off = 0;
    int blue = 0;

    board_init();

    put_str("\r\nS32K344 CAN test, CAN0 on PTA6 (RX) / PTA7 (TX), ");
    put_uint(BITRATE / 1000u);
    put_str(" kbit/s\r\n");

    /* TJA1043 normal mode: EN and STB_N both high */
    gpio_write(PIN_CAN0_STB, 1);
    pin_func(PIN_CAN0_STB, 0, 1);
    gpio_write(PIN_CAN0_EN, 1);
    pin_func(PIN_CAN0_EN, 0, 1);
    pin_func(PIN_CAN0_ERRN, 0, 0);

    /* FlexCAN0 pins: RX is routed through input multiplexer 512 (index 0), TX is alternate function 4 */
    pin_func(PIN_CAN0_RX, 0, 0);
    pin_imcr(0, 2);
    pin_func(PIN_CAN0_TX, 4, 1);

    put_str("transceiver ERRN pin: ");
    put_str(gpio_read(PIN_CAN0_ERRN) ? "high (ok)" : "LOW (fault)");
    put_str("\r\n");

    self_test();

    int r = can0_init(BITRATE, 0);
    if (r != 0) {
        put_str("CAN init failed at stage ");
        put_uint((uint32_t)-r);
        put_str("\r\n");
        led_set(LED_RED, 1);
        for (;;)
            ;
    }
    put_str("bus mode, MCR ");
    put_hex(can0_mcr(), 8);
    put_str(", sending ID 0x100 every second\r\n");

    next_send = millis() + 1000u;

    for (;;) {
        uint32_t now = millis();

        if ((int32_t)(now - next_send) >= 0) {
            next_send += PERIOD_MS;
            seq++;

            uint8_t tx[8] = { (uint8_t)seq, (uint8_t)(seq >> 8), (uint8_t)(seq >> 16), (uint8_t)(seq >> 24),
                              'S', '3', '2', 'K' };
            can0_send(ID_REQUEST, tx, 8);
            blue = !blue;
            led_set(LED_BLUE, blue);

            uint32_t sent_at = now;
            int answered = 0;
            while (!answered && millis() - sent_at < REPLY_WAIT_MS) {
                uint32_t id;
                uint8_t rx[8], len;

                if (can0_recv(&id, rx, &len) && id == ID_REPLY && len == 8 && rx[0] == tx[0] && rx[1] == tx[1] &&
                    rx[2] == tx[2] && rx[3] == tx[3])
                    answered = 1;
            }

            if (answered) {
                misses = 0;
                led_set(LED_RED, 0);
                led_set(LED_GREEN, 1);
                green_off = millis() + 100u;
                put_str("can ok, seq ");
                put_uint(seq);
                put_str(", round trip ");
                put_uint(millis() - sent_at);
                put_str(" ms\r\n");
            } else {
                int acked = can0_tx_done();
                if (++misses >= MAX_MISSES)
                    led_set(LED_RED, 1);
                put_str("no CAN reply to seq ");
                put_uint(seq);
                put_str(acked ? " (frame was acknowledged)" : " (frame not acknowledged by anyone)");
                put_str(", MCR ");
                put_hex(can0_mcr(), 8);
                put_str(", TIMER ");
                put_hex(can0_timer(), 4);
                put_str(", ESR1 ");
                put_hex(can0_esr1(), 8);
                put_str(", ECR ");
                put_hex(can0_ecr(), 8);
                put_str("\r\n");
            }
        }

        if (green_off && (int32_t)(millis() - green_off) >= 0) {
            led_set(LED_GREEN, 0);
            green_off = 0;
        }
    }
}
