/* Ethernet link test: the board answers ARP and ping at 192.168.100.2 and takes text commands over UDP port 5000.
 * The PC side is scripts/eth.py; the laptop's port is 192.168.100.1/24 (NetworkManager profile "s32-board").
 * The USB serial console (LPUART6, /dev/ttyACM0, 115200 8N1) logs bring-up and link changes and answers "status".
 *
 * UDP commands (one per datagram, each answered by one datagram to the sender's address and port):
 *   ping                 -> pong
 *   echo <bytes>         -> <bytes>              (any payload, up to 1467 bytes)
 *   status               -> ok up_ms=... link=... counters
 *   led <r|g|b> <0|1>    -> ok                   (the board's RGB LED)
 *   stream <hz>          -> ok stream <hz>       then "tel <seq> <ms>" datagrams at <hz> (1..1000), 0 stops
 *   anything else        -> err unknown command
 * LEDs: green = link up at 100 Mbit/s, blue toggles on every command, red = Ethernet bring-up failed. */

#include "board.h"
#include "eth.h"
#include "net.h"

#define LOG LPUART6_BASE

#define UDP_PORT        5000u
#define LINK_POLL_MS    250u
#define STREAM_MAX_HZ   1000u

static const uint8_t mac[6] = { 0x02, 0x00, 0x53, 0x32, 0x34, 0x34 }; /* locally administered */
static const uint8_t ip[4] = { 192, 168, 100, 2 };

static uint32_t stream_period, stream_next, stream_seq;
static int blue;

static char out[NET_UDP_MAX + 1];
static uint32_t out_len;

static void put_str(const char *s) { uart_puts(LOG, s); }
static void put_uint(uint32_t v) { uart_put_uint(LOG, v); }

static void put_hex(uint32_t v, int digits)
{
    put_str("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(LOG, "0123456789ABCDEF"[(v >> (4 * i)) & 0xFu]);
}

/* reply builder: no printf */
static void o_str(const char *s)
{
    while (*s && out_len < NET_UDP_MAX)
        out[out_len++] = *s++;
}

static void o_uint(uint32_t v)
{
    char digits[10];
    int n = 0;

    do {
        digits[n++] = (char)('0' + v % 10u);
        v /= 10u;
    } while (v);
    while (n && out_len < NET_UDP_MAX)
        out[out_len++] = digits[--n];
}

static void o_send(void)
{
    net_reply((const uint8_t *)out, out_len);
    out_len = 0;
}

/* 1 if the datagram starts with the word `w` followed by the end or a space; *arg points after the space */
static int word(const uint8_t *d, uint32_t n, const char *w, const uint8_t **arg, uint32_t *arg_len)
{
    uint32_t i = 0;

    for (; w[i]; i++)
        if (i >= n || d[i] != (uint8_t)w[i])
            return 0;
    if (i < n && d[i] != ' ')
        return 0;
    *arg = i < n ? d + i + 1 : d + n;
    *arg_len = i < n ? n - i - 1 : 0;
    return 1;
}

static int parse_uint(const uint8_t *s, uint32_t n, uint32_t *out_v)
{
    uint32_t v = 0;

    if (n == 0 || n > 9)
        return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (s[i] < '0' || s[i] > '9')
            return 0;
        v = v * 10u + (uint32_t)(s[i] - '0');
    }
    *out_v = v;
    return 1;
}

static void link_str(void)
{
    if (eth_link_speed() == 0) {
        o_str("down");
        return;
    }
    o_uint((uint32_t)eth_link_speed());
    o_str(eth_link_full() ? "F" : "H");
}

static void status_line(void)
{
    const struct eth_stats *e = eth_get_stats();
    const struct net_stats *s = net_get_stats();

    o_str("ok up_ms="); o_uint(millis());
    o_str(" link="); link_str();
    o_str(" rx="); o_uint(e->rx_frames);
    o_str(" tx="); o_uint(e->tx_frames);
    o_str(" rx_err="); o_uint(e->rx_errors);
    o_str(" rx_ovr="); o_uint(e->rx_overruns);
    o_str(" tx_busy="); o_uint(e->tx_busy);
    o_str(" arp="); o_uint(s->arp_replies);
    o_str(" ping="); o_uint(s->pings);
    o_str(" udp_in="); o_uint(s->udp_in);
    o_str(" udp_out="); o_uint(s->udp_out);
    o_str(" stream_hz="); o_uint(stream_period ? 1000u / stream_period : 0);
}

static void on_command(const uint8_t *d, uint32_t n)
{
    const uint8_t *arg;
    uint32_t arg_len, v;

    blue = !blue;
    led_set(LED_BLUE, blue);
    out_len = 0;

    if (word(d, n, "ping", &arg, &arg_len)) {
        o_str("pong");
    } else if (word(d, n, "echo", &arg, &arg_len)) {
        for (uint32_t i = 0; i < arg_len && out_len < NET_UDP_MAX; i++)
            out[out_len++] = (char)arg[i];
    } else if (word(d, n, "status", &arg, &arg_len)) {
        status_line();
    } else if (word(d, n, "led", &arg, &arg_len)) {
        unsigned led = 3;

        if (arg_len == 3 && arg[1] == ' ' && (arg[2] == '0' || arg[2] == '1'))
            led = arg[0] == 'r' ? LED_RED : arg[0] == 'g' ? LED_GREEN : arg[0] == 'b' ? LED_BLUE : 3u;
        if (led == 3) {
            o_str("err usage: led <r|g|b> <0|1>");
        } else {
            led_set(led, arg[2] == '1');
            o_str("ok");
        }
    } else if (word(d, n, "stream", &arg, &arg_len)) {
        if (!parse_uint(arg, arg_len, &v) || v > STREAM_MAX_HZ) {
            o_str("err usage: stream <0..1000 hz>");
        } else {
            stream_period = v ? 1000u / v : 0;
            stream_next = millis();
            stream_seq = 0;
            o_str("ok stream ");
            o_uint(v);
        }
    } else {
        o_str("err unknown command");
    }
    o_send();
}

static void log_status(void)
{
    out_len = 0;
    status_line();
    out[out_len] = 0;
    put_str(out + 3); /* without the "ok " */
    put_str("\r\n");
    out_len = 0;
}

int main(void)
{
    board_init();
    put_str("\r\ns32k344_eth: core ");
    put_uint(core_clk_hz() / 1000000u);
    put_str(" MHz, IP 192.168.100.2, UDP port 5000\r\n");

    net_init(mac, ip, UDP_PORT, on_command);
    int rc = eth_init(mac);

    put_str("eth_init ");
    put_str(rc == 0 ? "ok" : "FAILED stage -");
    if (rc != 0)
        put_uint((uint32_t)-rc);
    put_str(", clock mux ");
    put_hex(eth_clock_status(), 8);
    put_str(", MAC version ");
    put_hex(eth_mac_version(), 4);
    if (rc == 0 || rc == -4) {
        put_str(", PHY addr ");
        put_uint(eth_phy_addr());
        put_str(" id ");
        put_hex(eth_phy_id(), 8);
    }
    put_str("\r\n");
    if (rc != 0) {
        led_set(LED_RED, 1);
        put_str("Ethernet unavailable; console only\r\n");
    }

    uint32_t last_poll = 0;
    int link = 0, link_state = 0;
    char line[32];
    uint32_t line_len = 0;

    for (;;) {
        uint32_t now = millis();

        if (rc == 0) {
            net_poll();

            if (now - last_poll >= LINK_POLL_MS) {
                last_poll = now;
                int up = eth_link_poll();
                int state = eth_link_speed() * 2 + eth_link_full();

                if (state != link_state) {
                    if (up) {
                        put_str("link up 100 Mbit/s ");
                        put_str(eth_link_full() ? "full duplex\r\n" : "half duplex\r\n");
                        net_announce();
                    } else if (eth_link_speed() == 10) {
                        put_str("link up at 10 Mbit/s: unsupported (MAC clocks are fixed for 100)\r\n");
                    } else {
                        put_str("link down\r\n");
                    }
                    if (!up)
                        stream_period = 0;
                    led_set(LED_GREEN, up);
                    link = up;
                    link_state = state;
                }
            }

            if (stream_period && link && net_has_peer() && (int32_t)(now - stream_next) >= 0) {
                stream_next += stream_period;
                if ((int32_t)(now - stream_next) > (int32_t)(10u * stream_period))
                    stream_next = now + stream_period; /* fell far behind: skip rather than burst */
                out_len = 0;
                o_str("tel ");
                o_uint(stream_seq++);
                o_str(" ");
                o_uint(now);
                o_send();
            }
        }

        int c = uart_getc(LOG);

        if (c == '\r' || c == '\n') {
            line[line_len] = 0;
            if (line_len == 6 && line[0] == 's' && line[1] == 't' && line[2] == 'a' && line[3] == 't' &&
                line[4] == 'u' && line[5] == 's') {
                log_status();
                put_str("dma status ");
                put_hex(eth_dma_status(), 8);
                put_str(", phy bmsr ");
                put_hex(eth_phy_read(1), 4);
                put_str(" ctrl1 ");
                put_hex(eth_phy_read(0x1E), 4);
                put_str("\r\n");
            } else if (line_len) {
                put_str("console: status\r\n");
            }
            line_len = 0;
        } else if (c >= 0 && line_len < sizeof(line) - 1u) {
            line[line_len++] = (char)c;
        }
    }
}
