#ifndef NET_H
#define NET_H

#include <stdint.h>

/* Minimal IPv4 on top of eth.c: answers ARP and ping, and exchanges UDP datagrams on one port.
 * No fragmentation, no options, no routing: the PC must be on the same subnet. */

/* Called for every UDP datagram to our IP and port (payload only). */
typedef void (*net_udp_handler)(const uint8_t *data, uint32_t len);

void net_init(const uint8_t mac[6], const uint8_t ip[4], uint16_t port, net_udp_handler handler);

/* Handle all received frames. Call from the main loop. */
void net_poll(void);

/* Reply to whoever sent the last datagram (address and port learned from it). 0 ok, -1 no peer yet / queue full. */
int net_reply(const uint8_t *data, uint32_t len);
int net_has_peer(void);
const uint8_t *net_peer_ip(void);
uint16_t net_peer_port(void);

/* Gratuitous ARP: tells the PC our MAC right away (send when the link comes up). */
void net_announce(void);

struct net_stats {
    uint32_t arp_replies, pings, udp_in, udp_out, dropped;
};
const struct net_stats *net_get_stats(void);

#define NET_UDP_MAX 1472u /* payload that fits in one 1500-byte IP packet */

#endif
