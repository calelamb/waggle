/* Code is copied to the program RAM of a real .8xp (0xD1A881) and runs there. Zeroed data goes to the start of
   the heap region of a CE program. Adapted from the Pico lab's kernel/link.ld (same authors). */
MEMORY { flash : ORIGIN = 0x000000, LENGTH = 0x20000       /* 0x20000 holds the version header */
         ram   : ORIGIN = 0xD1A881, LENGTH = 0x10000
         bss   : ORIGIN = 0xD052C6, LENGTH = 0x0D3A }      /* up to the result block at 0xD06000 */
SECTIONS {
  .boot  : { KEEP(*(.boot)) } >flash
  .bootver 0x80 : { KEEP(*(.bootver)) } >flash
  .pad 0x100 : { BYTE(0) } >flash
  .ram   : { __ram_start = .; *(.text .text.*) *(.rodata .rodata.*) *(.data .data.*); __ram_end = .; } >ram AT>flash
  __ram_size = __ram_end - __ram_start; __ram_load = LOADADDR(.ram);
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) } >bss
  /DISCARD/ : { *(.comment) *(.note*) }
}
