/* Register-level driver for the S32K344 EMAC (Synopsys Ethernet QoS) with the KSZ8091RND PHY in RMII mode.
 * The PHY outputs the 50 MHz RMII reference clock into PTC0; the MAC's RX and TX clocks are that clock divided by 2
 * (25 MHz = 100 Mbit/s RMII), so only 100 Mbit/s is advertised. Register layout from the NuttX s32k3xx port. */

#include "eth.h"
#include "board.h"

#define REG32(addr) (*(volatile uint32_t *)(addr))

#define EMAC_BASE           0x40480000u
#define MAC_CONFIGURATION   REG32(EMAC_BASE + 0x0000u)
#define MAC_PACKET_FILTER   REG32(EMAC_BASE + 0x0008u)
#define MAC_Q0_TX_FLOW_CTRL REG32(EMAC_BASE + 0x0070u)
#define MAC_RXQ_CTRL0       REG32(EMAC_BASE + 0x00A0u)
#define MAC_VERSION         REG32(EMAC_BASE + 0x0110u)
#define MAC_HW_FEATURE1     REG32(EMAC_BASE + 0x0120u)
#define MAC_MDIO_ADDRESS    REG32(EMAC_BASE + 0x0200u)
#define MAC_MDIO_DATA       REG32(EMAC_BASE + 0x0204u)
#define MAC_ADDRESS0_HIGH   REG32(EMAC_BASE + 0x0300u)
#define MAC_ADDRESS0_LOW    REG32(EMAC_BASE + 0x0304u)
#define MTL_RXQ_DMA_MAP0    REG32(EMAC_BASE + 0x0C30u)
#define MTL_TXQ0_OPMODE     REG32(EMAC_BASE + 0x0D00u)
#define MTL_RXQ0_OPMODE     REG32(EMAC_BASE + 0x0D30u)
#define DMA_MODE            REG32(EMAC_BASE + 0x1000u)
#define DMA_SYSBUS_MODE     REG32(EMAC_BASE + 0x1004u)
#define DMA_CH0_CONTROL     REG32(EMAC_BASE + 0x1100u)
#define DMA_CH0_TX_CONTROL  REG32(EMAC_BASE + 0x1104u)
#define DMA_CH0_RX_CONTROL  REG32(EMAC_BASE + 0x1108u)
#define DMA_CH0_TXDESC_LIST REG32(EMAC_BASE + 0x1114u)
#define DMA_CH0_RXDESC_LIST REG32(EMAC_BASE + 0x111Cu)
#define DMA_CH0_TXDESC_TAIL REG32(EMAC_BASE + 0x1120u)
#define DMA_CH0_RXDESC_TAIL REG32(EMAC_BASE + 0x1128u)
#define DMA_CH0_TXDESC_RLEN REG32(EMAC_BASE + 0x112Cu)
#define DMA_CH0_RXDESC_RLEN REG32(EMAC_BASE + 0x1130u)
#define DMA_CH0_STATUS      REG32(EMAC_BASE + 0x1160u)

#define CFG_RE   (1u << 0)
#define CFG_TE   (1u << 1)
#define CFG_DM   (1u << 13) /* full duplex */
#define CFG_FES  (1u << 14) /* 100 Mbit/s */
#define CFG_PS   (1u << 15) /* 10/100 port */
#define CFG_ACS  (1u << 20) /* strip pad and CRC ... */
#define CFG_CST  (1u << 21) /* ... also for Ethernet II frames */

#define MDIO_GB        (1u << 0)
#define MDIO_GOC_WRITE (1u << 2)
#define MDIO_GOC_READ  (3u << 2)
#define MDIO_CR_48MHZ  (3u << 8) /* CSR clock 35-60 MHz: MDC = clock / 26 = 1.8 MHz */

#define DMA_MODE_SWR    (1u << 0)
#define SYSBUS_AAL      (1u << 12)
#define DMA_TX_ST       (1u << 0)
#define DMA_RX_SR       (1u << 0)
#define DMA_PBL(n)      ((uint32_t)(n) << 16)
#define DMA_RBSZ(n)     ((uint32_t)(n) << 1) /* receive buffer size in bytes, bits 14:1 */
#define DMA_STAT_RBU    (1u << 7)
#define DMA_STAT_ALL    0x3FFFC7u

#define MTL_TSF         (1u << 1)
#define MTL_TXQEN       (2u << 2)
#define MTL_RSF         (1u << 5)
#define MTL_TQS(bytes)  ((((bytes) / 256u) - 1u) << 16)
#define MTL_RQS(bytes)  ((((bytes) / 256u) - 1u) << 20)
#define RXQ0EN_GENERIC  2u

/* Descriptors: TX read format d0 buffer, d2 length, d3 OWN/FD/LD/frame length; RX read format d0 buffer,
 * d3 OWN/IOC/BUF1V; RX write-back d3 OWN/FD/LD/ES/packet length */
#define DES3_OWN   (1u << 31)
#define TDES3_FD   (1u << 29)
#define TDES3_LD   (1u << 28)
#define RDES3_IOC  (1u << 30)
#define RDES3_CTXT (1u << 30)
#define RDES3_FD   (1u << 29)
#define RDES3_LD   (1u << 28)
#define RDES3_BUF1V (1u << 24)
#define RDES3_ES   (1u << 15)
#define RDES3_PL   0x7FFFu

/* Clock generator muxes 7, 8, 9 = EMAC RX, TX and timestamp clocks */
#define MC_CGM_BASE    0x402D8000u
#define CGM_CSC(m)     REG32(MC_CGM_BASE + 0x300u + 0x40u * (m))
#define CGM_CSS(m)     REG32(MC_CGM_BASE + 0x304u + 0x40u * (m))
#define CGM_DC0(m)     REG32(MC_CGM_BASE + 0x308u + 0x40u * (m))
#define CGM_UPD(m)     REG32(MC_CGM_BASE + 0x33Cu + 0x40u * (m))
#define CGM_CLK_SW     (1u << 2)
#define CGM_SWIP       (1u << 16)
#define CGM_DC_DE      (1u << 31)
#define CGM_SRC_RMII_REF 0x18u /* EMAC_RMII_TX_CLK pad */

/* Device configuration: RMII/MII select */
#define DCM_DCMRWF1    REG32(0x402AC600u)
#define DCMRWF1_RMII   (1u << 7)

#define PRTN2_COFB1_EMAC (1u << 0)

/* Pins: index = port * 32 + number */
#define PIN_TXD1    36u  /* PTB4  */
#define PIN_TXD0    37u  /* PTB5  */
#define PIN_REF_CLK 64u  /* PTC0, 50 MHz from the PHY */
#define PIN_CRS_DV  79u  /* PTC15 */
#define PIN_RX_ER   80u  /* PTC16 */
#define PIN_RXD1    104u /* PTD8  */
#define PIN_RXD0    105u /* PTD9  */
#define PIN_MDIO    112u /* PTD16 */
#define PIN_MDC     113u /* PTD17 */
#define PIN_TX_EN   137u /* PTE9  */
#define PIN_PHY_RST 149u /* PTE21, active low */

/* KSZ8091 registers */
#define PHY_BMCR       0u
#define PHY_BMSR       1u
#define PHY_ID1        2u
#define PHY_ID2        3u
#define PHY_ANAR       4u
#define PHY_CTRL1      0x1Eu /* bits 2:0 operation mode */
#define BMCR_ANEN      (1u << 12)
#define BMCR_ANRESTART (1u << 9)
#define BMSR_LINK      (1u << 2)
#define ANAR_100_FD_HD 0x0181u /* 100BASE-TX full + half, IEEE 802.3 selector */
#define KSZ_ID1        0x0022u

#define TX_COUNT 4u
#define RX_COUNT 8u
#define BUF_SIZE 1536u
#define WAIT_LOOPS 1000000u

struct desc {
    volatile uint32_t d0, d1, d2, d3;
};

/* .bss lives in SRAM, which the EMAC DMA can reach; the core runs with its data cache off */
static struct desc tx_ring[TX_COUNT] __attribute__((aligned(16)));
static struct desc rx_ring[RX_COUNT] __attribute__((aligned(16)));
static uint8_t tx_buf[TX_COUNT][BUF_SIZE] __attribute__((aligned(8)));
static uint8_t rx_buf[RX_COUNT][BUF_SIZE] __attribute__((aligned(8)));
static uint32_t tx_next, rx_next;

static uint32_t phy_addr, phy_id;
static int link_speed, link_full;
static struct eth_stats stats;

static inline void dsb(void)
{
    __asm volatile("dsb" ::: "memory");
}

static int wait_for(volatile uint32_t *reg, uint32_t mask, uint32_t value)
{
    for (uint32_t i = 0; i < WAIT_LOOPS; i++)
        if ((*reg & mask) == value)
            return 1;
    return 0;
}

static void delay_ms(uint32_t n)
{
    uint32_t start = millis();

    while (millis() - start < n)
        ;
}

static int mux_select(uint32_t mux, uint32_t src, uint32_t div)
{
    CGM_CSC(mux) = src << 24;
    CGM_DC0(mux) = CGM_DC_DE | ((div - 1u) << 16);
    if (!wait_for(&CGM_UPD(mux), 1u, 0) || !wait_for(&CGM_CSS(mux), CGM_SWIP, 0))
        return -1;
    CGM_CSC(mux) |= CGM_CLK_SW;
    if (!wait_for(&CGM_CSS(mux), CGM_SWIP, 0))
        return -1;
    /* the switch only succeeds while the source clock runs */
    return wait_for(&CGM_CSS(mux), 0x3Fu << 24, src << 24) ? 0 : -1;
}

static int mdio_wait(void)
{
    return wait_for(&MAC_MDIO_ADDRESS, MDIO_GB, 0) ? 0 : -1;
}

uint32_t eth_phy_read(uint32_t reg)
{
    if (mdio_wait() != 0)
        return 0xFFFFu;
    MAC_MDIO_ADDRESS = (phy_addr << 21) | (reg << 16) | MDIO_CR_48MHZ | MDIO_GOC_READ | MDIO_GB;
    if (mdio_wait() != 0)
        return 0xFFFFu;
    return MAC_MDIO_DATA & 0xFFFFu;
}

static void phy_write(uint32_t reg, uint32_t value)
{
    if (mdio_wait() != 0)
        return;
    MAC_MDIO_DATA = value & 0xFFFFu;
    MAC_MDIO_ADDRESS = (phy_addr << 21) | (reg << 16) | MDIO_CR_48MHZ | MDIO_GOC_WRITE | MDIO_GB;
    mdio_wait();
}

static void pins_init(void)
{
    pin_func(PIN_MDC, 3, 1);
    pin_func(PIN_MDIO, 3, 1);    pin_imcr(803 - 512, 2);
    pin_func(PIN_TXD0, 1, 1);
    pin_func(PIN_TXD1, 1, 1);
    pin_func(PIN_TX_EN, 6, 1);
    pin_func(PIN_REF_CLK, 0, 0); pin_imcr(808 - 512, 4);
    pin_func(PIN_RXD0, 0, 0);    pin_imcr(806 - 512, 3);
    pin_func(PIN_RXD1, 0, 0);    pin_imcr(807 - 512, 3);
    pin_func(PIN_CRS_DV, 0, 0);  pin_imcr(804 - 512, 2);
    pin_func(PIN_RX_ER, 0, 0);   pin_imcr(805 - 512, 1);

    /* keep the PHY out of reset; it already runs (and outputs the reference clock) on the board pull-up */
    gpio_write(PIN_PHY_RST, 1);
    pin_func(PIN_PHY_RST, 0, 1);
}

static void rx_arm(uint32_t i)
{
    rx_ring[i].d0 = (uint32_t)rx_buf[i];
    rx_ring[i].d1 = 0;
    rx_ring[i].d2 = 0;
    dsb();
    rx_ring[i].d3 = DES3_OWN | RDES3_IOC | RDES3_BUF1V;
}

static void dma_init(void)
{
    for (uint32_t i = 0; i < TX_COUNT; i++) {
        tx_ring[i].d0 = 0;
        tx_ring[i].d1 = 0;
        tx_ring[i].d2 = 0;
        tx_ring[i].d3 = 0;
    }
    for (uint32_t i = 0; i < RX_COUNT; i++)
        rx_arm(i);
    tx_next = rx_next = 0;
    dsb();

    DMA_SYSBUS_MODE = SYSBUS_AAL;
    DMA_CH0_CONTROL = 0; /* descriptors back to back (skip length 0) */
    DMA_CH0_TXDESC_RLEN = TX_COUNT - 1u;
    DMA_CH0_TXDESC_LIST = (uint32_t)&tx_ring[0];
    DMA_CH0_TXDESC_TAIL = (uint32_t)&tx_ring[0]; /* nothing to send yet */
    DMA_CH0_RXDESC_RLEN = RX_COUNT - 1u;
    DMA_CH0_RXDESC_LIST = (uint32_t)&rx_ring[0];
    DMA_CH0_RXDESC_TAIL = (uint32_t)&rx_ring[RX_COUNT]; /* past the end: the DMA stops only on descriptors it does not own */
    DMA_CH0_TX_CONTROL = DMA_PBL(8) | DMA_TX_ST;
    DMA_CH0_RX_CONTROL = DMA_PBL(8) | DMA_RBSZ(BUF_SIZE) | DMA_RX_SR;
}

static void mtl_init(void)
{
    uint32_t hw = MAC_HW_FEATURE1;
    uint32_t rx_fifo = 128u << (hw & 0x1Fu), tx_fifo = 128u << ((hw >> 6) & 0x1Fu);

    if (rx_fifo < 256u)
        rx_fifo = 256u;
    if (tx_fifo < 256u)
        tx_fifo = 256u;
    MTL_TXQ0_OPMODE = MTL_TSF | MTL_TXQEN | MTL_TQS(tx_fifo);
    MTL_RXQ_DMA_MAP0 = 0;
    MTL_RXQ0_OPMODE = MTL_RSF | MTL_RQS(rx_fifo);
    MAC_RXQ_CTRL0 = RXQ0EN_GENERIC;
}

static int phy_init(void)
{
    for (phy_addr = 0; phy_addr < 32u; phy_addr++)
        if (eth_phy_read(PHY_ID1) == KSZ_ID1)
            break;
    if (phy_addr == 32u) {
        phy_addr = 0;
        return -1;
    }
    phy_id = (eth_phy_read(PHY_ID1) << 16) | eth_phy_read(PHY_ID2);

    /* the MAC clocks are fixed at 25 MHz, so advertise 100 Mbit/s only, then renegotiate if that changed anything */
    if ((eth_phy_read(PHY_ANAR) & 0x03E1u) != ANAR_100_FD_HD || !(eth_phy_read(PHY_BMCR) & BMCR_ANEN)) {
        phy_write(PHY_ANAR, ANAR_100_FD_HD);
        phy_write(PHY_BMCR, BMCR_ANEN | BMCR_ANRESTART);
    }
    return 0;
}

int eth_init(const uint8_t mac[6])
{
    DCM_DCMRWF1 |= DCMRWF1_RMII; /* sampled by the MAC at reset */
    if (mc_me_enable(2, 1, PRTN2_COFB1_EMAC) != 0)
        return -1;

    pins_init();
    delay_ms(10);
    if (mux_select(7, CGM_SRC_RMII_REF, 2) != 0 || mux_select(8, CGM_SRC_RMII_REF, 2) != 0 ||
        mux_select(9, CGM_SRC_RMII_REF, 2) != 0)
        return -2;

    DMA_MODE = DMA_MODE_SWR;
    if (!wait_for(&DMA_MODE, DMA_MODE_SWR, 0))
        return -3;

    MAC_MDIO_ADDRESS = MDIO_CR_48MHZ;
    dma_init();
    mtl_init();

    MAC_ADDRESS0_HIGH = (uint32_t)mac[4] | ((uint32_t)mac[5] << 8);
    MAC_ADDRESS0_LOW = (uint32_t)mac[0] | ((uint32_t)mac[1] << 8) | ((uint32_t)mac[2] << 16) | ((uint32_t)mac[3] << 24);
    MAC_PACKET_FILTER = 0; /* own unicast address and broadcast */
    MAC_Q0_TX_FLOW_CTRL = 0;
    MAC_CONFIGURATION = CFG_PS | CFG_FES | CFG_DM | CFG_ACS | CFG_CST; /* RE/TE once the link is up */

    if (phy_init() != 0)
        return -4;
    return 0;
}

int eth_link_poll(void)
{
    eth_phy_read(PHY_BMSR); /* link status is latched low: the second read is the present state */
    int up = (eth_phy_read(PHY_BMSR) & BMSR_LINK) != 0;
    uint32_t mode = eth_phy_read(PHY_CTRL1) & 7u; /* 1 10 half, 2 100 half, 5 10 full, 6 100 full, 0 negotiating */
    int speed = 0, full = 0;

    if (up && (mode == 2u || mode == 6u)) {
        speed = 100;
        full = mode == 6u;
    } else if (up && (mode == 1u || mode == 5u)) {
        speed = 10; /* not usable with the fixed 25 MHz MAC clocks; reported so the log shows why */
        full = mode == 5u;
    }

    if (speed != link_speed || full != link_full) {
        uint32_t cfg = CFG_PS | CFG_FES | CFG_ACS | CFG_CST | (full ? CFG_DM : 0);

        MAC_CONFIGURATION = cfg; /* stop before changing duplex */
        if (speed == 100)
            MAC_CONFIGURATION = cfg | CFG_RE | CFG_TE;
        link_speed = speed;
        link_full = full;
    }
    return link_speed == 100;
}

int eth_recv(uint8_t *buf, uint32_t *len)
{
    for (;;) {
        uint32_t i = rx_next, d3 = rx_ring[i].d3;

        if (d3 & DES3_OWN) {
            if (DMA_CH0_STATUS & DMA_STAT_RBU) { /* ran out of descriptors earlier: they are free again, resume */
                stats.rx_overruns++;
                DMA_CH0_STATUS = DMA_STAT_RBU;
                DMA_CH0_RXDESC_TAIL = (uint32_t)&rx_ring[RX_COUNT];
            }
            return 0;
        }

        uint32_t n = d3 & RDES3_PL;
        int good = (d3 & (RDES3_FD | RDES3_LD | RDES3_ES | RDES3_CTXT)) == (RDES3_FD | RDES3_LD) &&
                   n >= 14u && n <= ETH_MAX_FRAME;

        if (good) {
            for (uint32_t k = 0; k < n; k++)
                buf[k] = rx_buf[i][k];
            *len = n;
            stats.rx_frames++;
        } else {
            stats.rx_errors++;
        }

        rx_arm(i);
        rx_next = (i + 1u) % RX_COUNT;
        dsb();
        DMA_CH0_RXDESC_TAIL = (uint32_t)&rx_ring[RX_COUNT];
        if (good)
            return 1;
    }
}

int eth_send(const uint8_t *frame, uint32_t len)
{
    uint32_t i = tx_next;

    if (link_speed != 100 || len > ETH_MAX_FRAME || (tx_ring[i].d3 & DES3_OWN)) {
        stats.tx_busy++;
        return -1;
    }
    for (uint32_t k = 0; k < len; k++)
        tx_buf[i][k] = frame[k];

    tx_ring[i].d0 = (uint32_t)tx_buf[i];
    tx_ring[i].d1 = 0;
    tx_ring[i].d2 = len;
    dsb();
    tx_ring[i].d3 = DES3_OWN | TDES3_FD | TDES3_LD | len; /* checksum/CRC control 0: MAC pads and appends the CRC */
    tx_next = (i + 1u) % TX_COUNT;
    dsb();
    DMA_CH0_TXDESC_TAIL = (uint32_t)&tx_ring[tx_next]; /* the DMA sends up to, not including, the tail */
    stats.tx_frames++;
    return 0;
}

const struct eth_stats *eth_get_stats(void) { return &stats; }
int eth_link_speed(void) { return link_speed; }
int eth_link_full(void) { return link_full; }
uint32_t eth_phy_addr(void) { return phy_addr; }
uint32_t eth_phy_id(void) { return phy_id; }
uint32_t eth_mac_version(void) { return MAC_VERSION; }
uint32_t eth_dma_status(void) { return DMA_CH0_STATUS & DMA_STAT_ALL; }
uint32_t eth_clock_status(void) { return CGM_CSS(7); }
