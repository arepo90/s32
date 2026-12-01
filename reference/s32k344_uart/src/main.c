/* UART link test: sends "ping N" to the ESP32 once a second and expects "pong N" back.
 *   LPUART0 (PTA2 RX, PTA3 TX)   link to the ESP32-S3
 *   LPUART6 (PTA15/PTA16)        log to the PC on /dev/ttyACM0 at 115200
 * LEDs: blue blinks on every ping, green flashes on a good pong, red stays on after 3 missed replies. */

#include "board.h"

#define LINK LPUART0_BASE
#define LOG  LPUART6_BASE

#define PING_PERIOD_MS 1000u
#define MAX_MISSES     3u

static int starts_with(const char *s, const char *prefix)
{
    while (*prefix)
        if (*s++ != *prefix++)
            return 0;
    return 1;
}

static uint32_t parse_uint(const char *s)
{
    uint32_t v = 0;

    while (*s >= '0' && *s <= '9')
        v = v * 10u + (uint32_t)(*s++ - '0');
    return v;
}

int main(void)
{
    char line[32];
    unsigned len = 0;
    uint32_t seq = 0, misses = 0, sent_at = 0, green_off = 0;
    int answered = 1, blue = 0;

    board_init();

    uart_puts(LOG, "\r\nS32K344 UART test: link on LPUART0 (PTA2 RX, PTA3 TX), 115200 8N1\r\n");
    uart_puts(LOG, "core ");
    uart_put_uint(LOG, core_clk_hz() / 1000000u);
    uart_puts(LOG, " MHz, AIPS_PLAT ");
    uart_put_uint(LOG, aips_plat_clk_hz() / 1000000u);
    uart_puts(LOG, " MHz, AIPS_SLOW ");
    uart_put_uint(LOG, aips_slow_clk_hz() / 1000000u);
    uart_puts(LOG, " MHz\r\n");

    uint32_t next_ping = millis() + PING_PERIOD_MS;

    for (;;) {
        uint32_t now = millis();

        if ((int32_t)(now - next_ping) >= 0) {
            if (!answered) {
                uart_puts(LOG, "no reply to ping ");
                uart_put_uint(LOG, seq);
                uart_puts(LOG, "\r\n");
                if (++misses >= MAX_MISSES)
                    led_set(LED_RED, 1);
            }
            seq++;
            uart_puts(LINK, "ping ");
            uart_put_uint(LINK, seq);
            uart_putc(LINK, '\n');
            sent_at = now;
            answered = 0;
            next_ping += PING_PERIOD_MS;
            blue = !blue;
            led_set(LED_BLUE, blue);
        }

        int c;
        while ((c = uart_getc(LINK)) >= 0) {
            if (c == '\r')
                continue;
            if (c != '\n') {
                if (len < sizeof line - 1)
                    line[len++] = (char)c;
                continue;
            }

            line[len] = 0;
            len = 0;
            if (starts_with(line, "pong ") && parse_uint(line + 5) == seq && !answered) {
                answered = 1;
                misses = 0;
                led_set(LED_RED, 0);
                led_set(LED_GREEN, 1);
                green_off = now + 100u;
                uart_puts(LOG, "pong ");
                uart_put_uint(LOG, seq);
                uart_puts(LOG, " ok, round trip ");
                uart_put_uint(LOG, now - sent_at);
                uart_puts(LOG, " ms\r\n");
            } else {
                uart_puts(LOG, "unexpected: ");
                uart_puts(LOG, line);
                uart_puts(LOG, "\r\n");
            }
        }

        if (green_off && (int32_t)(now - green_off) >= 0) {
            led_set(LED_GREEN, 0);
            green_off = 0;
        }
    }
}
