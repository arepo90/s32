/* Linker script: S32K344 (Cortex-M7 core 0), run from internal program flash.
 *
 * Memory map (from the S32K344 reference manual / NXP and NuttX S32K3 ports):
 *   0x00000000  ITCM          64 KB
 *   0x20000000  DTCM         128 KB   (stack lives here)
 *   0x00400000  Program flash 4 MB    (boot header, then code; last 128 KB reserved for HSE firmware)
 *   0x20400000  SRAM         272 KB   (the last 48 KB of the 320 KB are reserved by HSE firmware)
 *
 * The vector table sits at an 8 KB boundary (the flash erase unit) after the 8 KB boot header sector.
 */

MEMORY
{
  BOOT  (rx)  : ORIGIN = 0x00400000, LENGTH = 0x00002000
  FLASH (rx)  : ORIGIN = 0x00402000, LENGTH = 0x003DE000
  ITCM  (rwx) : ORIGIN = 0x00000000, LENGTH = 64K
  DTCM  (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
  SRAM  (rwx) : ORIGIN = 0x20400000, LENGTH = 272K
}

ENTRY(Reset_Handler)

/* Consumed by startup.S (ECC initialisation) and boot_header.c */
__vtor_addr   = ORIGIN(FLASH);
__stack_top   = ORIGIN(DTCM) + LENGTH(DTCM);
__sram_start  = ORIGIN(SRAM);
__sram_end    = ORIGIN(SRAM) + LENGTH(SRAM);
__dtcm_start  = ORIGIN(DTCM);
__dtcm_end    = ORIGIN(DTCM) + LENGTH(DTCM);
__itcm_start  = ORIGIN(ITCM);
__itcm_end    = ORIGIN(ITCM) + LENGTH(ITCM);

SECTIONS
{
  .boot_header :
  {
    KEEP(*(.boot_header))
  } > BOOT

  .text :
  {
    KEEP(*(.vectors))
    *(.text .text.*)
    *(.rodata .rodata.*)
    . = ALIGN(8);
  } > FLASH

  .ARM.exidx :
  {
    *(.ARM.exidx*)
  } > FLASH

  /* Initialised data: runs from SRAM, stored in flash. 8-byte alignment keeps ECC word writes whole. */
  .data : ALIGN(8)
  {
    __data_start = .;
    *(.data .data.*)
    . = ALIGN(8);
    __data_end = .;
  } > SRAM AT > FLASH
  __data_load = LOADADDR(.data);

  .bss (NOLOAD) : ALIGN(8)
  {
    __bss_start = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(8);
    __bss_end = .;
  } > SRAM

  /DISCARD/ :
  {
    *(.comment)
    *(.note*)
  }
}
