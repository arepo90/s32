/* Vector table and reset entry for the S32K344 Cortex-M7 core 0. */

    .syntax unified
    .cpu cortex-m7
    .thumb

    .section .vectors, "a", %progbits
    .align 7
    .global __vectors
__vectors:
    .word __stack_top
    .word Reset_Handler
    .word NMI_Handler
    .word HardFault_Handler
    .word MemManage_Handler
    .word BusFault_Handler
    .word UsageFault_Handler
    .word 0
    .word 0
    .word 0
    .word 0
    .word SVC_Handler
    .word DebugMon_Handler
    .word 0
    .word PendSV_Handler
    .word SysTick_Handler

    .section .text.Reset_Handler, "ax", %progbits
    .global Reset_Handler
    .type Reset_Handler, %function
    .thumb_func
Reset_Handler:
    cpsid   i

    /* All RAMs are ECC protected and must be written in full 64-bit words before they are first read.
     * Registers only here: the stack is not usable until its memory has been initialised. */
    movs    r0, #0
    movs    r1, #0

    ldr     r2, =__sram_start
    ldr     r3, =__sram_end
1:  strd    r0, r1, [r2], #8
    cmp     r2, r3
    blo     1b

    ldr     r2, =__dtcm_start
    ldr     r3, =__dtcm_end
2:  strd    r0, r1, [r2], #8
    cmp     r2, r3
    blo     2b

    ldr     r2, =__itcm_start
    ldr     r3, =__itcm_end
3:  strd    r0, r1, [r2], #8
    cmp     r2, r3
    blo     3b

    ldr     sp, =__stack_top
    bl      c_startup
4:  b       4b
    .size Reset_Handler, . - Reset_Handler

    .section .text.Default_Handler, "ax", %progbits
    .type Default_Handler, %function
    .thumb_func
Default_Handler:
5:  b       5b
    .size Default_Handler, . - Default_Handler

    .macro weak_handler name
    .weak \name
    .thumb_set \name, Default_Handler
    .endm

    weak_handler NMI_Handler
    weak_handler HardFault_Handler
    weak_handler MemManage_Handler
    weak_handler BusFault_Handler
    weak_handler UsageFault_Handler
    weak_handler SVC_Handler
    weak_handler DebugMon_Handler
    weak_handler PendSV_Handler
    weak_handler SysTick_Handler
