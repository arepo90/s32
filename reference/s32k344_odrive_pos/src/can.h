#ifndef CAN_H
#define CAN_H

#include <stdint.h>

/* Classic CAN (11-bit IDs, up to 8 data bytes) on FlexCAN0: RX PTA6, TX PTA7 to the on-board TJA1043 transceiver. */

/* Enable clocks and bring the module up at `bitrate` (500000 or 250000, ...).
 * loopback=1 keeps frames inside the controller for a self test (the bus is not used).
 * Returns 0 on success, or a negative stage number: -1 clocks, -2 leaving low power, -3 soft reset,
 * -4 entering freeze mode, -5 leaving freeze mode, -6 unsupported bitrate. */
int can0_init(uint32_t bitrate, int loopback);

/* Queue a frame in the transmit mailbox. Returns immediately; poll can0_tx_done() for completion. */
void can0_send(uint32_t id, const uint8_t *data, uint8_t len);

/* 1 once the queued frame went out and was acknowledged, 0 while pending (also when nobody acknowledges) */
int can0_tx_done(void);

/* 1 and the frame in *id / data / *len if one arrived, else 0 */
int can0_recv(uint32_t *id, uint8_t *data, uint8_t *len);

uint32_t can0_mcr(void);   /* module configuration register: shows freeze/halt state */
uint32_t can0_timer(void); /* free-running timer: stands still while the module is frozen */
uint32_t can0_esr1(void); /* error and status register 1 */
uint32_t can0_ecr(void);  /* error counters: transmit in bits 7:0, receive in bits 15:8 */

#endif
