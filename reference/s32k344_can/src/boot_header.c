/* Image Vector Table read by the S32K3 boot ROM at the start of program flash (0x00400000).
 * Layout: 0x00 marker, 0x04 boot configuration word, 0x0C core 0 start address (= vector table). */

#include <stdint.h>

extern const char __vtor_addr[];

#define IVT_MARKER   0x5AA55AA5u
#define BCW_CM7_0_EN 0x1u

__attribute__((section(".boot_header"), used))
const uint32_t boot_header[64] = {
    [0] = IVT_MARKER,
    [1] = BCW_CM7_0_EN,
    [2] = 0xFFFFFFFFu,
    [3] = (uint32_t)__vtor_addr,
    [4] = 0xFFFFFFFFu,
    [5] = 0,                    /* core 1 not used */
    [6] = 0xFFFFFFFFu,
    [7] = 0,
    [8] = 0xFFFFFFFFu,
    [9] = 0,                    /* lifecycle configuration word */
};
