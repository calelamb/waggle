; The way back from a sum to 8 or 16 bits (runtime/kernels.h; the reference is wgl_requant in kernels.c):
;
;   int32 wgl_requant(int24 a, const wgl_scale_t *s);
;   void  wgl_requant_row(uint8_t *out, const uint8_t *in, uint8_t in_type, uint24 n, const wgl_scale_t *s);
;
; result = clamp(floor((clamp(a, +-4194303) * mult + 2^(shift-1)) / 2^shift), low, high), shift 1..30.
; It is computed as floor((floor(p / 2^(shift-1)) + 1) / 2), the same number, so no 32-bit constant is built.
;
; wgl_scale_t: low (int16, +0), high (int16, +2), mult (+4), shift (+5), wide (+6).
; Calling convention: see dot.s. A 32-bit result goes back with its top byte in E and the rest in HL.

	.assume	adl=1

; The core. In: HL = a, IX = the scale. Out: HL = the result (sign-extended), E = its sign byte.
; Clobbers A, BC, D, IY. Between the multiply and the clamp the 32-bit number is B:C:D:E, B the top.
	.section .text._wgl_scale_core,"ax",@progbits
.Lcore:
	push	hl
	ld	iy,0
	add	iy,sp			; (iy+0..2) = a
	ld	a,(iy+2)
	add	a,0x40			; bit 7 set: outside -2^22 .. 2^22-1
	jp	m,.Lbig
	jr	nz,.Lsmall
	ld	a,(iy+0)		; a top byte of 0xC0: only -2^22 itself is out
	or	a,(iy+1)
	jr	nz,.Lsmall
	inc	(iy+0)
	jr	.Lsmall
.Lbig:
	ld	hl,0x3FFFFF
	bit	7,(iy+2)
	jr	z,.Lclamped
	ld	hl,0xC00001
.Lclamped:
	ld	(iy+0),hl
.Lsmall:
	ld	a,(ix+4)		; mult
	ld	b,(iy+0)
	ld	c,a
	mlt	bc			; bits 0..15 of the product
	ld	d,(iy+1)
	ld	e,a
	mlt	de			; bits 8..23
	ld	h,(iy+2)
	ld	l,a
	mlt	hl			; bits 16..31
	bit	7,(iy+2)		; the top byte of a is signed: take mult * 256 off again
	jr	z,.Lpositive
	ld	(iy+0),a
	ld	a,h
	sub	a,(iy+0)
	ld	h,a
.Lpositive:
	ld	a,b
	add	a,e			; byte 1
	ld	b,a
	ld	e,c			; byte 0
	ld	a,d
	adc	a,l			; byte 2
	ld	c,a
	ld	a,h
	adc	a,0			; byte 3
	ld	d,b
	ld	b,a
	pop	hl			; drop a

	ld	a,(ix+5)
	dec	a			; shift right by shift-1: whole bytes first
	ld	l,a
.Lbytes:
	ld	a,l
	cp	a,8
	jr	c,.Lbits
	sub	a,8
	ld	l,a
	ld	e,d
	ld	d,c
	ld	c,b
	ld	a,b
	add	a,a
	sbc	a,a
	ld	b,a
	jr	.Lbytes
.Lbits:
	or	a,a
	jr	z,.Lround
.Lbit:
	sra	b
	rr	c
	rr	d
	rr	e
	dec	l
	jr	nz,.Lbit
.Lround:
	ld	a,e			; add 1, then halve
	add	a,1
	ld	e,a
	ld	a,d
	adc	a,0
	ld	d,a
	ld	a,c
	adc	a,0
	ld	c,a
	ld	a,b
	adc	a,0
	ld	b,a
	sra	b
	rr	c
	rr	d
	rr	e

	ld	a,d			; does it fit in 16 bits? Then B and C repeat the sign of D
	add	a,a
	sbc	a,a
	cp	a,c
	jr	nz,.Lfar
	cp	a,b
	jr	nz,.Lfar
	ld	a,d
	add	a,a
	sbc	hl,hl
	ld	h,d
	ld	l,e			; HL = the value in 24 bits
	call	.Llow			; DE = low
	or	a,a
	sbc	hl,de
	add	hl,de			; keeps the sign flag of the subtraction
	jp	m,.Luse			; value < low
	call	.Lhigh			; DE = high
	ex	de,hl
	or	a,a
	sbc	hl,de			; high - value
	add	hl,de
	ex	de,hl
	jp	m,.Luse			; high < value
	jr	.Lsign
.Lfar:
	bit	7,b
	jr	z,.Labove
	call	.Llow
	jr	.Luse
.Labove:
	call	.Lhigh
.Luse:
	ex	de,hl
.Lsign:
	push	hl
	add	hl,hl
	sbc	a,a
	ld	e,a
	pop	hl
	ret

; DE = low, or high, sign-extended to 24 bits. Keeps HL.
.Llow:
	push	hl
	ld	a,(ix+1)
	add	a,a
	sbc	hl,hl
	ld	h,(ix+1)
	ld	l,(ix+0)
	ex	de,hl
	pop	hl
	ret
.Lhigh:
	push	hl
	ld	a,(ix+3)
	add	a,a
	sbc	hl,hl
	ld	h,(ix+3)
	ld	l,(ix+2)
	ex	de,hl
	pop	hl
	ret

	.global	_wgl_requant
	.type	_wgl_requant,@function
_wgl_requant:				; a sp+3, s sp+6
	ld	iy,0
	add	iy,sp
	push	ix
	ld	ix,(iy+6)
	ld	hl,(iy+3)
	call	.Lcore
	pop	ix
	ret

; The argument slots hold the pointers and the count as the loop goes. After "push ix" and with IY = SP:
; out iy+6, in iy+9, in_type iy+12, n iy+15, s iy+18.
	.global	_wgl_requant_row
	.type	_wgl_requant_row,@function
_wgl_requant_row:
	push	ix
	ld	iy,0
	add	iy,sp
	ld	ix,(iy+18)
.Lrow:
	ld	iy,0
	add	iy,sp
	ld	hl,(iy+15)
	ld	de,0
	or	a,a
	sbc	hl,de
	jr	z,.Lrowdone
	dec	hl
	ld	(iy+15),hl
	ld	hl,(iy+9)
	ld	e,(hl)
	inc	hl
	ld	a,(iy+12)
	cp	a,1			; WGL_I16, low byte first
	jr	z,.Lwordin
	ld	(iy+9),hl
	ld	a,e
	add	a,a
	sbc	hl,hl
	ld	l,e
	jr	.Lgot
.Lwordin:
	ld	d,(hl)
	inc	hl
	ld	(iy+9),hl
	ld	a,d
	add	a,a
	sbc	hl,hl
	ld	h,d
	ld	l,e
.Lgot:
	call	.Lcore
	ld	iy,0
	add	iy,sp
	ex	de,hl			; DE = the result
	ld	hl,(iy+6)
	ld	(hl),e
	inc	hl
	ld	a,(ix+6)		; wide
	or	a,a
	jr	z,.Lstored
	ld	(hl),d
	inc	hl
.Lstored:
	ld	(iy+6),hl
	jr	.Lrow
.Lrowdone:
	pop	ix
	ret
