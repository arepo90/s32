/* C runtime setup, entered from Reset_Handler once RAM ECC is initialised. */

#include <stdint.h>

#define REG32(addr) (*(volatile uint32_t *)(addr))

#define SWT0_BASE 0x40270000u
#define SWT0_CR   REG32(SWT0_BASE + 0x00u)
#define SWT0_SR   REG32(SWT0_BASE + 0x10u)
#define SCB_VTOR  REG32(0xE000ED08u)

extern uint32_t __data_start, __data_end, __data_load, __bss_start, __bss_end;
extern const char __vtor_addr[];
extern int main(void);

void c_startup(void)
{
    /* Software watchdog 0 may be armed out of reset: unlock it and clear WEN (CR keeps only MAP0-7 and WND). */
    SWT0_SR = 0xC520u;
    SWT0_SR = 0xD928u;
    SWT0_CR = 0xFF000000u | (1u << 7);

    SCB_VTOR = (uint32_t)__vtor_addr;

    const uint32_t *src = &__data_load;
    for (uint32_t *dst = &__data_start; dst < &__data_end;)
        *dst++ = *src++;

    for (uint32_t *dst = &__bss_start; dst < &__bss_end;)
        *dst++ = 0;

    main();
    for (;;)
        ;
}
