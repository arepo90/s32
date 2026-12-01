#ifndef ETH_H
#define ETH_H

#include <stdint.h>

/* Ethernet on the EMAC with the on-board KSZ8091RND PHY (RMII, RJ45 J7). Polled: no interrupts are used. */

#define ETH_MAX_FRAME 1514u /* destination MAC .. payload, without the CRC */

/* Clocks, pins, MAC and DMA, then find the PHY and start auto-negotiation (100 Mbit/s only).
 * Returns 0 on success, or a negative stage number: -1 EMAC clock gate, -2 no 50 MHz RMII reference clock from the PHY
 * (clock mux did not switch), -3 EMAC reset did not finish, -4 no PHY answered on MDIO. */
int eth_init(const uint8_t mac[6]);

/* Read the PHY link state and program the MAC speed/duplex when it changes. Call every few hundred ms.
 * Returns 1 while the link is up. */
int eth_link_poll(void);

/* 1 if a frame was received: copied to buf (at most ETH_MAX_FRAME bytes), length in *len. Bad frames are counted and dropped. */
int eth_recv(uint8_t *buf, uint32_t *len);

/* Queue a frame (destination MAC .. payload; the MAC pads it and adds the CRC). 0 ok, -1 no free descriptor or link down. */
int eth_send(const uint8_t *frame, uint32_t len);

struct eth_stats {
    uint32_t rx_frames, rx_errors, rx_overruns, tx_frames, tx_busy;
};
const struct eth_stats *eth_get_stats(void);

int eth_link_speed(void);  /* 10 or 100, 0 while down */
int eth_link_full(void);   /* 1 full duplex */
uint32_t eth_phy_addr(void);
uint32_t eth_phy_id(void);       /* PHYID1 << 16 | PHYID2 */
uint32_t eth_phy_read(uint32_t reg);
uint32_t eth_mac_version(void);
uint32_t eth_dma_status(void);   /* DMA channel 0 status, for diagnostics */
uint32_t eth_clock_status(void); /* MC_CGM mux 7 (EMAC RX clock) select status */

#endif
