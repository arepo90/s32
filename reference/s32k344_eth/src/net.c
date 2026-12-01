/* Minimal IPv4 responder: ARP, ICMP echo and one UDP port. Frames are built in place in a single buffer. */

#include "net.h"
#include "eth.h"

#define ETHERTYPE_IP  0x0800u
#define ETHERTYPE_ARP 0x0806u
#define PROTO_ICMP    1u
#define PROTO_UDP     17u

/* Offsets into a frame */
#define ETH_DST   0u
#define ETH_SRC   6u
#define ETH_TYPE  12u
#define ETH_HDR   14u
#define IP_HDR    ETH_HDR
#define UDP_HDR   (IP_HDR + 20u)
#define UDP_DATA  (UDP_HDR + 8u)

static uint8_t my_mac[6], my_ip[4];
static uint16_t my_port;
static net_udp_handler on_udp;

static int peer_valid;
static uint8_t peer_mac[6], peer_ip[4];
static uint16_t peer_port;
static uint16_t ip_id;

static uint8_t rx[ETH_MAX_FRAME], tx[ETH_MAX_FRAME];
static struct net_stats stats;

static uint16_t rd16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }

static void wr16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
}

static void copy(uint8_t *dst, const uint8_t *src, uint32_t n)
{
    while (n--)
        *dst++ = *src++;
}

static int same(const uint8_t *a, const uint8_t *b, uint32_t n)
{
    while (n--)
        if (*a++ != *b++)
            return 0;
    return 1;
}

/* Internet checksum (RFC 1071) */
static uint16_t checksum(const uint8_t *p, uint32_t len)
{
    uint32_t sum = 0;

    for (; len > 1u; len -= 2u, p += 2)
        sum += rd16(p);
    if (len)
        sum += (uint32_t)p[0] << 8;
    while (sum >> 16)
        sum = (sum & 0xFFFFu) + (sum >> 16);
    return (uint16_t)~sum;
}

static void eth_header(uint8_t *f, const uint8_t *dst, uint32_t type)
{
    copy(f + ETH_DST, dst, 6);
    copy(f + ETH_SRC, my_mac, 6);
    wr16(f + ETH_TYPE, type);
}

static void ip_header(uint8_t *f, const uint8_t *dst, uint32_t proto, uint32_t payload_len)
{
    uint8_t *ip = f + IP_HDR;

    ip[0] = 0x45; /* version 4, 20-byte header */
    ip[1] = 0;
    wr16(ip + 2, 20u + payload_len);
    wr16(ip + 4, ip_id++);
    wr16(ip + 6, 0x4000u); /* don't fragment */
    ip[8] = 64;
    ip[9] = (uint8_t)proto;
    wr16(ip + 10, 0);
    copy(ip + 12, my_ip, 4);
    copy(ip + 16, dst, 4);
    wr16(ip + 10, checksum(ip, 20));
}

static void send_arp(uint32_t op, const uint8_t *dst_mac, const uint8_t *target_mac, const uint8_t *target_ip)
{
    uint8_t *a = tx + ETH_HDR;

    eth_header(tx, dst_mac, ETHERTYPE_ARP);
    wr16(a + 0, 1);              /* Ethernet */
    wr16(a + 2, ETHERTYPE_IP);
    a[4] = 6;
    a[5] = 4;
    wr16(a + 6, op);
    copy(a + 8, my_mac, 6);
    copy(a + 14, my_ip, 4);
    copy(a + 18, target_mac, 6);
    copy(a + 24, target_ip, 4);
    if (eth_send(tx, ETH_HDR + 28u) != 0)
        stats.dropped++;
}

static void handle_arp(uint32_t len)
{
    const uint8_t *a = rx + ETH_HDR;

    if (len < ETH_HDR + 28u || rd16(a) != 1u || rd16(a + 2) != ETHERTYPE_IP || rd16(a + 6) != 1u)
        return;
    if (!same(a + 24, my_ip, 4))
        return;
    send_arp(2, a + 8, a + 8, a + 14);
    stats.arp_replies++;
}

static void handle_icmp(const uint8_t *ip, uint32_t ip_len, uint32_t hdr_len)
{
    const uint8_t *icmp = ip + hdr_len;
    uint32_t n = ip_len - hdr_len;

    if (n < 8u || icmp[0] != 8u || ETH_HDR + 20u + n > ETH_MAX_FRAME) /* echo request only */
        return;

    uint8_t *out = tx + IP_HDR + 20u;

    eth_header(tx, rx + ETH_SRC, ETHERTYPE_IP);
    copy(out, icmp, n);
    out[0] = 0; /* echo reply */
    wr16(out + 2, 0);
    wr16(out + 2, checksum(out, n));
    ip_header(tx, ip + 12, PROTO_ICMP, n);
    if (eth_send(tx, ETH_HDR + 20u + n) != 0)
        stats.dropped++;
    stats.pings++;
}

static void handle_udp(const uint8_t *ip, uint32_t ip_len, uint32_t hdr_len)
{
    const uint8_t *udp = ip + hdr_len;
    uint32_t n;

    if (ip_len < hdr_len + 8u || rd16(udp + 2) != my_port)
        return;
    n = rd16(udp + 4);
    if (n < 8u || n > ip_len - hdr_len)
        return;

    copy(peer_mac, rx + ETH_SRC, 6);
    copy(peer_ip, ip + 12, 4);
    peer_port = rd16(udp);
    peer_valid = 1;
    stats.udp_in++;
    if (on_udp)
        on_udp(udp + 8, n - 8u);
}

static void handle_ip(uint32_t len)
{
    const uint8_t *ip = rx + IP_HDR;
    uint32_t hdr_len, ip_len;

    if (len < ETH_HDR + 20u || (ip[0] >> 4) != 4u)
        return;
    hdr_len = (ip[0] & 0xFu) * 4u;
    ip_len = rd16(ip + 2);
    if (hdr_len < 20u || ip_len < hdr_len || ETH_HDR + ip_len > len)
        return;
    if ((rd16(ip + 6) & 0x3FFFu) != 0) /* fragments are not reassembled */
        return;
    if (!same(ip + 16, my_ip, 4) || checksum(ip, hdr_len) != 0)
        return;

    if (ip[9] == PROTO_ICMP)
        handle_icmp(ip, ip_len, hdr_len);
    else if (ip[9] == PROTO_UDP)
        handle_udp(ip, ip_len, hdr_len);
}

void net_init(const uint8_t mac[6], const uint8_t ip[4], uint16_t port, net_udp_handler handler)
{
    copy(my_mac, mac, 6);
    copy(my_ip, ip, 4);
    my_port = port;
    on_udp = handler;
}

void net_poll(void)
{
    uint32_t len;

    while (eth_recv(rx, &len)) {
        uint32_t type = rd16(rx + ETH_TYPE);

        if (type == ETHERTYPE_ARP)
            handle_arp(len);
        else if (type == ETHERTYPE_IP)
            handle_ip(len);
    }
}

int net_reply(const uint8_t *data, uint32_t len)
{
    if (!peer_valid || len > NET_UDP_MAX)
        return -1;

    uint8_t *udp = tx + UDP_HDR;

    eth_header(tx, peer_mac, ETHERTYPE_IP);
    wr16(udp + 0, my_port);
    wr16(udp + 2, peer_port);
    wr16(udp + 4, 8u + len);
    wr16(udp + 6, 0); /* UDP checksum is optional over IPv4; the Ethernet CRC covers the link */
    copy(tx + UDP_DATA, data, len);
    ip_header(tx, peer_ip, PROTO_UDP, 8u + len);
    if (eth_send(tx, UDP_DATA + len) != 0) {
        stats.dropped++;
        return -1;
    }
    stats.udp_out++;
    return 0;
}

void net_announce(void)
{
    static const uint8_t bcast[6] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
    static const uint8_t zero[6] = { 0, 0, 0, 0, 0, 0 };

    send_arp(1, bcast, zero, my_ip); /* request for our own address */
}

int net_has_peer(void) { return peer_valid; }
const uint8_t *net_peer_ip(void) { return peer_ip; }
uint16_t net_peer_port(void) { return peer_port; }
const struct net_stats *net_get_stats(void) { return &stats; }
