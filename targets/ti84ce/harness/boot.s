; Boot code for running a C program on the emulated eZ80 without any TI code (stub boot ROM).
; Adapted from the Pico lab's kernel/boot.s (same authors).
	.assume	adl=1
	.section .boot,"ax"
	.global	_start
	.db	0x5B, 0xC3			; jp.lil start  (reset enters in 16-bit mode)
	.d24	_start
_start:
	di
	ld	sp, 0xD1A87E			; where the stack of a CE C program starts
	ld	a, 3
	.db	0xED, 0x39, 0x01		; out0 (1),a: 48 MHz
	ld	hl, __ram_load			; the program runs from RAM, like a .8xp
	ld	de, __ram_start
	ld	bc, __ram_size
	ldir
	call	_main
.Lstop:
	halt					; the host sees "halted=1"
	jr	.Lstop
	.section .bootver,"ax"			; at 0x80: version routines the emulator reads to pick revision M hardware
	jp	_ver
	.skip	8
	jp	_ver_rev
	jp	_ver
_ver:	ld	a, 5
	ld	b, 7
	ret
_ver_rev:
	ld	a, 6
	ret
