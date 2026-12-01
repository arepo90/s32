#ifndef BOARD_H
#define BOARD_H

#include <stdint.h>

#define LPUART0_BASE 0x40328000u /* link to the ESP32: RX PTA2, TX PTA3 */
#define LPUART6_BASE 0x40340000u /* PC console through the on-board USB: RX PTA15, TX PTA16 */

#define LED_RED   0u
#define LED_GREEN 1u
#define LED_BLUE  2u

/* Clocks, pins, LEDs, SysTick timebase and both UARTs (115200 8N1). Never returns on a hardware fault. */
void board_init(void);

void led_set(unsigned led, int on);

void uart_putc(uint32_t base, char c);
void uart_puts(uint32_t base, const char *s);
void uart_put_uint(uint32_t base, uint32_t value);
int uart_getc(uint32_t base); /* -1 when nothing has been received */

/* Milliseconds since board_init(); call at least every 300 ms to keep the count valid. */
uint32_t millis(void);

/* Frequencies read back from the clock generator, for logging */
uint32_t core_clk_hz(void);
uint32_t aips_plat_clk_hz(void);
uint32_t aips_slow_clk_hz(void);

/* Pin and clock helpers shared with the CAN and Ethernet code */
void pin_func(uint32_t pin, uint32_t sss, int output); /* pin = port * 32 + number; sss selects the alternate function */
void pin_imcr(uint32_t index, uint32_t sss);           /* input multiplexer, index = IMCR number - 512 */
void gpio_write(uint32_t pin, int level);
int gpio_read(uint32_t pin);
int cofb2_enable(uint32_t mask);                       /* ungate a partition 1 peripheral, 0 on success */
int mc_me_enable(uint32_t partition, uint32_t cofb, uint32_t mask); /* any partition / clock-gate set */

#endif
