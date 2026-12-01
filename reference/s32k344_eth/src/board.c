/* Register-level board support for the FRDM-A-S32K344: pins, peripheral clocks, LPUARTs, LEDs, timebase.
 * Runs on the reset clock tree (FIRC 48 MHz) and does not change it. */

#include "board.h"

#define REG32(addr) (*(volatile uint32_t *)(addr))
#define REG8(addr)  (*(volatile uint8_t *)(addr))

/* SIUL2 pin control */
#define SIUL2_BASE    0x40290000u
#define SIUL2_MSCR(n) REG32(SIUL2_BASE + 0x240u + 4u * (n))
#define SIUL2_IMCR(n) REG32(SIUL2_BASE + 0xA40u + 4u * (n))
#define SIUL2_GPDO(n) REG8(SIUL2_BASE + 0x1300u + (n) + 3u - 2u * ((n) % 4u))
#define MSCR_IBE      (1u << 19)
#define MSCR_OBE      (1u << 21)

/* Mode entry and peripheral clock gating (partition 1) */
#define MC_ME_BASE        0x402DC000u
#define MC_ME_CTL_KEY     REG32(MC_ME_BASE + 0x000u)
#define COFB2_LPUART0     (1u << 10)
#define COFB2_LPUART6     (1u << 16)

/* Clock generation: system clock dividers */
#define MC_CGM_BASE   0x402D8000u
#define MC_CGM_DC_0   REG32(MC_CGM_BASE + 0x308u) /* core */
#define MC_CGM_DC_1   REG32(MC_CGM_BASE + 0x30Cu) /* AIPS_PLAT_CLK: LPUART0 */
#define MC_CGM_DC_2   REG32(MC_CGM_BASE + 0x310u) /* AIPS_SLOW_CLK: LPUART1-7 */
#define FIRC_HZ       48000000u

/* LPUART registers */
#define LPUART_BAUD(b) REG32((b) + 0x10u)
#define LPUART_STAT(b) REG32((b) + 0x14u)
#define LPUART_CTRL(b) REG32((b) + 0x18u)
#define LPUART_DATA(b) REG32((b) + 0x1Cu)
#define STAT_ERRORS    ((1u << 16) | (1u << 17) | (1u << 18) | (1u << 19)) /* PF FE NF OR, write 1 to clear */
#define STAT_OR        (1u << 19)
#define STAT_RDRF      (1u << 21)
#define STAT_TDRE      (1u << 23)
#define CTRL_RE        (1u << 18)
#define CTRL_TE        (1u << 19)

/* SysTick */
#define SYST_CSR REG32(0xE000E010u)
#define SYST_RVR REG32(0xE000E014u)
#define SYST_CVR REG32(0xE000E018u)

static const uint8_t led_pins[3] = { 29, 30, 31 }; /* PTA29 red, PTA30 green, PTA31 blue; active high */

static uint32_t cgm_div_hz(uint32_t dc)
{
    if (!(dc & (1u << 31)))
        return 0;
    return FIRC_HZ / (((dc >> 16) & 0xFu) + 1u);
}

uint32_t core_clk_hz(void)      { return cgm_div_hz(MC_CGM_DC_0); }
uint32_t aips_plat_clk_hz(void) { return cgm_div_hz(MC_CGM_DC_1); }
uint32_t aips_slow_clk_hz(void) { return cgm_div_hz(MC_CGM_DC_2); }

void led_set(unsigned led, int on)
{
    SIUL2_GPDO(led_pins[led]) = on ? 1 : 0;
}

static void fault(void)
{
    led_set(LED_RED, 1);
    for (;;)
        ;
}

void pin_func(uint32_t pin, uint32_t sss, int output)
{
    SIUL2_MSCR(pin) = sss | MSCR_IBE | (output ? MSCR_OBE : 0);
}

/* Ungate a peripheral: `partition` 0..3, `cofb` clock-gate set 0..3, `mask` its bits. Returns 0 on success. */
int mc_me_enable(uint32_t partition, uint32_t cofb, uint32_t mask)
{
    uint32_t prtn = MC_ME_BASE + 0x100u + 0x200u * partition;

    if (REG32(prtn + 0x10u + 4u * cofb) & mask)
        return 0;

    REG32(prtn + 0x30u + 4u * cofb) |= mask;
    REG32(prtn + 0x00u) |= 1u; /* PCONF.PCE: partition clock on */
    REG32(prtn + 0x04u) = 1u;  /* PUPD.PCUD: apply */
    MC_ME_CTL_KEY = 0x5AF0u;
    MC_ME_CTL_KEY = 0xA50Fu;

    for (uint32_t i = 0; i < 1000000u; i++)
        if (REG32(prtn + 0x10u + 4u * cofb) & mask)
            return 0;
    return -1;
}

/* Ungate a peripheral in partition 1; returns 0 on success */
int cofb2_enable(uint32_t mask)
{
    return mc_me_enable(1, 2, mask);
}

/* 8N1 at the requested baud: choose the oversampling ratio (8..32) that gives the smallest error */
static int uart_init(uint32_t base, uint32_t clk_hz, uint32_t baud)
{
    uint32_t best_osr = 0, best_sbr = 0, best_err = 0xFFFFFFFFu;

    for (uint32_t osr = 32; osr >= 8; osr--) {
        uint32_t sbr = (clk_hz + (osr * baud) / 2u) / (osr * baud);
        if (sbr == 0 || sbr > 0x1FFFu)
            continue;
        uint32_t actual = clk_hz / (osr * sbr);
        uint32_t err = actual > baud ? actual - baud : baud - actual;
        if (err < best_err) {
            best_err = err;
            best_osr = osr;
            best_sbr = sbr;
        }
    }
    if (best_osr == 0 || best_err * 50u > baud) /* worse than 2 % */
        return -1;

    LPUART_CTRL(base) = 0;
    LPUART_BAUD(base) = ((best_osr - 1u) << 24) | best_sbr;
    LPUART_STAT(base) = STAT_ERRORS;
    LPUART_CTRL(base) = CTRL_TE | CTRL_RE;
    return 0;
}

void uart_putc(uint32_t base, char c)
{
    while (!(LPUART_STAT(base) & STAT_TDRE))
        ;
    LPUART_DATA(base) = (uint8_t)c;
}

void uart_puts(uint32_t base, const char *s)
{
    while (*s)
        uart_putc(base, *s++);
}

void uart_put_uint(uint32_t base, uint32_t value)
{
    char digits[10];
    int n = 0;

    do {
        digits[n++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value);
    while (n)
        uart_putc(base, digits[--n]);
}

int uart_getc(uint32_t base)
{
    uint32_t stat = LPUART_STAT(base);

    if (stat & STAT_OR) /* receiver stops after an overrun until the flag is cleared */
        LPUART_STAT(base) = STAT_OR;
    if (!(stat & STAT_RDRF))
        return -1;
    return (int)(LPUART_DATA(base) & 0xFFu);
}

static uint32_t ms, tick_acc, last_cvr, ticks_per_ms;

uint32_t millis(void)
{
    uint32_t cur = SYST_CVR & 0xFFFFFFu;

    tick_acc += (last_cvr - cur) & 0xFFFFFFu; /* SysTick counts down and wraps at 24 bits */
    last_cvr = cur;
    while (tick_acc >= ticks_per_ms) {
        tick_acc -= ticks_per_ms;
        ms++;
    }
    return ms;
}

void board_init(void)
{
    for (unsigned i = 0; i < 3; i++) {
        SIUL2_GPDO(led_pins[i]) = 0;
        SIUL2_MSCR(led_pins[i]) = MSCR_OBE;
    }

    uint32_t plat = aips_plat_clk_hz(), slow = aips_slow_clk_hz();
    if (core_clk_hz() == 0 || plat == 0 || slow == 0)
        fault();

    /* PTA2 LPUART0_RX, PTA3 LPUART0_TX; PTA15 LPUART6_RX, PTA16 LPUART6_TX */
    pin_func(2, 0, 0);   SIUL2_IMCR(699 - 512) = 1;
    pin_func(3, 6, 1);   SIUL2_IMCR(875 - 512) = 1;
    pin_func(15, 0, 0);  SIUL2_IMCR(705 - 512) = 2;
    pin_func(16, 5, 1);  SIUL2_IMCR(881 - 512) = 1;

    if (cofb2_enable(COFB2_LPUART0 | COFB2_LPUART6) != 0)
        fault();
    if (uart_init(LPUART0_BASE, plat, 115200) != 0 || uart_init(LPUART6_BASE, slow, 115200) != 0)
        fault();

    ticks_per_ms = core_clk_hz() / 1000u;
    SYST_RVR = 0xFFFFFFu;
    SYST_CVR = 0;
    SYST_CSR = 5; /* enable, clocked from the core */
    last_cvr = SYST_CVR & 0xFFFFFFu;
}

void pin_imcr(uint32_t index, uint32_t sss)
{
    SIUL2_IMCR(index) = sss;
}

void gpio_write(uint32_t pin, int level)
{
    SIUL2_GPDO(pin) = level ? 1 : 0;
}

int gpio_read(uint32_t pin)
{
    return REG8(SIUL2_BASE + 0x1500u + pin + 3u - 2u * (pin % 4u)) & 1;
}
