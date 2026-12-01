/* Register-level FlexCAN0 driver for classic CAN, one transmit and one receive mailbox. */

#include "can.h"
#include "board.h"

#define REG32(addr) (*(volatile uint32_t *)(addr))

#define CAN0_BASE    0x40304000u
#define CAN_MCR      REG32(CAN0_BASE + 0x00u)
#define CAN_CTRL1    REG32(CAN0_BASE + 0x04u)
#define CAN_TIMER    REG32(CAN0_BASE + 0x08u)
#define CAN_RXMGMASK REG32(CAN0_BASE + 0x10u)
#define CAN_CTRL2    REG32(CAN0_BASE + 0x34u)
#define CAN_ECR      REG32(CAN0_BASE + 0x1Cu)
#define CAN_ESR1     REG32(CAN0_BASE + 0x20u)
#define CAN_IFLAG1   REG32(CAN0_BASE + 0x30u)
#define CAN_MB(i, w) REG32(CAN0_BASE + 0x80u + 16u * (i) + 4u * (w)) /* word 0 control/status, 1 ID, 2-3 data */

#define MCR_MDIS    (1u << 31)
#define MCR_FRZ     (1u << 30)
#define MCR_HALT    (1u << 28)
#define MCR_NOTRDY  (1u << 27)
#define MCR_SOFTRST (1u << 25)
#define MCR_FRZACK  (1u << 24)
#define MCR_LPMACK  (1u << 20)
#define MCR_SRXDIS  (1u << 17)
#define MCR_IRMQ    (1u << 16)
#define MCR_AEN     (1u << 12)
#define MCR_FDEN    (1u << 11)
#define MCR_RFEN    (1u << 29)
#define MCR_MAXMB_MASK 0x7Fu

#define CTRL1_LPB   (1u << 12)
#define CTRL2_WRMFRZ (1u << 28)

/* Message buffer control word: CODE in bits 27:24, DLC in bits 19:16, IDE bit 21 */
#define CS_CODE(c)    ((uint32_t)(c) << 24)
#define CODE_RX_EMPTY 0x4u
#define CODE_TX_INACT 0x8u
#define CODE_TX_ABORT 0x9u
#define CODE_TX_DATA  0xCu
#define CS_IDE        (1u << 21)

/* Clock generator: mux 3 feeds the CAN protocol engine; it selects the 48 MHz FIRC at reset but its divider is off */
#define MC_CGM_BASE          0x402D8000u
#define MC_CGM_MUX3_DC0      REG32(MC_CGM_BASE + 0x3C8u)
#define MC_CGM_MUX3_UPD_STAT REG32(MC_CGM_BASE + 0x3FCu)
#define CGM_DC_DE            (1u << 31)

#define COFB2_FLEXCAN0 (1u << 1)

#define CAN_CLK_HZ  48000000u
#define TQ_PER_BIT  16u /* sync 1 + propagation 5 + phase 1 6 + phase 2 4: sample point at 75 % */
#define MB_COUNT    16u
#define TX_MB       0u
#define RX_FIRST    1u /* receive mailboxes 1..4, all accept every ID */
#define RX_COUNT    4u
#define WAIT_LOOPS  1000000u

static int tx_pending;

static int wait_for(volatile uint32_t *reg, uint32_t mask, uint32_t value)
{
    for (uint32_t i = 0; i < WAIT_LOOPS; i++)
        if ((*reg & mask) == value)
            return 1;
    return 0;
}

static int enable_clocks(void)
{
    if (cofb2_enable(COFB2_FLEXCAN0) != 0)
        return -1;

    if (!(MC_CGM_MUX3_DC0 & CGM_DC_DE)) {
        MC_CGM_MUX3_DC0 = CGM_DC_DE; /* divide by 1: 48 MHz */
        if (!wait_for(&MC_CGM_MUX3_UPD_STAT, 1u, 0))
            return -1;
    }
    return 0;
}

int can0_init(uint32_t bitrate, int loopback)
{
    static int clocks_ready;

    if (!clocks_ready) {
        if (enable_clocks() != 0)
            return -1;
        clocks_ready = 1;
    }

    if (bitrate == 0 || CAN_CLK_HZ % (bitrate * TQ_PER_BIT) != 0)
        return -6;
    uint32_t presdiv = CAN_CLK_HZ / (bitrate * TQ_PER_BIT) - 1u;
    if (presdiv > 255u)
        return -6;

    CAN_MCR &= ~MCR_MDIS;
    if (!wait_for(&CAN_MCR, MCR_LPMACK, 0))
        return -2;

    CAN_MCR |= MCR_SOFTRST;
    if (!wait_for(&CAN_MCR, MCR_SOFTRST, 0))
        return -3;

    CAN_MCR &= ~MCR_MDIS;
    CAN_MCR |= MCR_FRZ | MCR_HALT;
    if (!wait_for(&CAN_MCR, MCR_FRZACK, MCR_FRZACK))
        return -4;

    uint32_t mcr = CAN_MCR;
    mcr &= ~(MCR_MAXMB_MASK | MCR_SRXDIS | MCR_IRMQ | MCR_FDEN | MCR_RFEN);
    mcr |= MCR_AEN | (MB_COUNT - 1u);
    if (!loopback)
        mcr |= MCR_SRXDIS; /* ignore our own frames on the bus; loopback needs them */
    CAN_MCR = mcr;

    /* PRESDIV | RJW 4 tq | PSEG1 6 tq | PSEG2 4 tq | PROPSEG 5 tq */
    CAN_CTRL1 = (presdiv << 24) | (3u << 22) | (5u << 19) | (3u << 16) | 4u | (loopback ? CTRL1_LPB : 0u);

    /* All of the FlexCAN RAM has ECC and must be written before the module reads it. Reading uninitialised
     * words (the module scans the mask and filter RAM while receiving) is a non-correctable error that
     * freezes the module by itself. Writing the RAM from the CPU needs WRMFRZ while in freeze mode. */
    CAN_CTRL2 |= CTRL2_WRMFRZ;
    for (uint32_t off = 0x80u; off <= 0xADFu; off += 4u)
        REG32(CAN0_BASE + off) = 0;
    for (uint32_t off = 0xC20u; off <= 0x31FFu; off += 4u)
        REG32(CAN0_BASE + off) = 0;

    CAN_RXMGMASK = 0; /* every ID matches the receive mailbox */
    CAN_IFLAG1 = 0xFFFFFFFFu;
    for (uint32_t i = RX_FIRST; i < RX_FIRST + RX_COUNT; i++) {
        CAN_MB(i, 1) = 0;
        CAN_MB(i, 0) = CS_CODE(CODE_RX_EMPTY);
    }
    tx_pending = 0;

    CAN_MCR &= ~(MCR_HALT | MCR_FRZ);
    if (!wait_for(&CAN_MCR, MCR_FRZACK | MCR_NOTRDY, 0))
        return -5;
    return 0;
}

void can0_send(uint32_t id, const uint8_t *data, uint8_t len)
{
    uint32_t w0 = 0, w1 = 0;

    if (tx_pending) { /* an earlier frame is still waiting for an acknowledge: abort it */
        CAN_MB(TX_MB, 0) = CS_CODE(CODE_TX_ABORT);
        wait_for(&CAN_IFLAG1, 1u << TX_MB, 1u << TX_MB);
        tx_pending = 0;
    }

    if (len > 8)
        len = 8;
    for (uint8_t i = 0; i < len; i++) {
        if (i < 4)
            w0 |= (uint32_t)data[i] << (24 - 8 * i);
        else
            w1 |= (uint32_t)data[i] << (24 - 8 * (i - 4));
    }

    CAN_IFLAG1 = 1u << TX_MB;
    CAN_MB(TX_MB, 0) = CS_CODE(CODE_TX_INACT);
    CAN_MB(TX_MB, 1) = (id & 0x7FFu) << 18;
    CAN_MB(TX_MB, 2) = w0;
    CAN_MB(TX_MB, 3) = w1;
    CAN_MB(TX_MB, 0) = CS_CODE(CODE_TX_DATA) | ((uint32_t)len << 16);
    tx_pending = 1;
}

int can0_tx_done(void)
{
    if (tx_pending && (CAN_IFLAG1 & (1u << TX_MB))) {
        CAN_IFLAG1 = 1u << TX_MB;
        tx_pending = 0;
    }
    return !tx_pending;
}

int can0_recv(uint32_t *id, uint8_t *data, uint8_t *len)
{
    static uint32_t next = RX_FIRST; /* round robin so the oldest mailbox is not starved */

    for (uint32_t n = 0; n < RX_COUNT; n++) {
        uint32_t mb = RX_FIRST + (next - RX_FIRST + n) % RX_COUNT;
        if (!(CAN_IFLAG1 & (1u << mb)))
            continue;

        uint32_t cs = CAN_MB(mb, 0);
        uint32_t idw = CAN_MB(mb, 1);
        uint32_t w0 = CAN_MB(mb, 2);
        uint32_t w1 = CAN_MB(mb, 3);
        (void)CAN_TIMER; /* reading the timer unlocks the mailbox */
        CAN_IFLAG1 = 1u << mb;
        CAN_MB(mb, 0) = CS_CODE(CODE_RX_EMPTY); /* re-arm for the next frame */
        next = RX_FIRST + (mb - RX_FIRST + 1u) % RX_COUNT;

        *id = (cs & CS_IDE) ? (idw & 0x1FFFFFFFu) : ((idw >> 18) & 0x7FFu);
        *len = (uint8_t)((cs >> 16) & 0xFu);
        if (*len > 8)
            *len = 8;
        for (uint8_t i = 0; i < *len; i++)
            data[i] = (uint8_t)((i < 4 ? w0 : w1) >> (24 - 8 * (i % 4)));
        return 1;
    }
    return 0;
}

uint32_t can0_mcr(void)   { return CAN_MCR; }
uint32_t can0_timer(void) { return CAN_TIMER; }
uint32_t can0_esr1(void)  { return CAN_ESR1; }
uint32_t can0_ecr(void)  { return CAN_ECR; }
