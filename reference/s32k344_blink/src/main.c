/* FRDM-A-S32K344 blinky: cycles the on-board RGB LED red -> green -> blue.
 * Runs on the reset clock (48 MHz FIRC); no clock tree setup needed for this. */

#include <stdint.h>

#define REG32(addr) (*(volatile uint32_t *)(addr))
#define REG8(addr)  (*(volatile uint8_t *)(addr))

#define SIUL2_BASE    0x40290000u
#define SIUL2_MSCR(n) REG32(SIUL2_BASE + 0x240u + 4u * (n))
/* GPDO bytes are stored byte-swapped within each 32-bit word */
#define SIUL2_GPDO(n) REG8(SIUL2_BASE + 0x1300u + (n) + 3u - 2u * ((n) % 4u))

#define MSCR_OBE (1u << 21) /* output buffer enable; SSS = 0 selects plain GPIO */

/* Pin index = port * 32 + pin; all three LEDs are on port A and are active high. */
#define LED_RED   29u /* PTA29 */
#define LED_GREEN 30u /* PTA30 */
#define LED_BLUE  31u /* PTA31 */

static void delay(void)
{
    for (volatile uint32_t i = 0; i < 2000000u; i++)
        ;
}

int main(void)
{
    const uint32_t leds[3] = { LED_RED, LED_GREEN, LED_BLUE };

    for (int i = 0; i < 3; i++) {
        SIUL2_GPDO(leds[i]) = 0;
        SIUL2_MSCR(leds[i]) = MSCR_OBE;
    }

    for (;;) {
        for (int i = 0; i < 3; i++) {
            SIUL2_GPDO(leds[i]) = 1;
            delay();
            SIUL2_GPDO(leds[i]) = 0;
            delay();
        }
    }
}
