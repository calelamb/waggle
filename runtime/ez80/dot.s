; Dot products of int8 activations with int8, int4 and ternary weights, for the eZ80 in ADL mode.
; The contract is runtime/kernels.h; the reference for every result is runtime/kernels.c.
;
;   int24 wgl_dot_i8(const int8_t *x, const uint8_t *w, uint24 first, uint24 n);   and _i4, _t2
;
; C calling convention of ez80-clang: at entry (sp+0) is the return address, then one 3-byte slot per argument
; (x sp+3, w sp+6, first sp+9, n sp+12). The result goes back in HL (24 bits). IX and SP have to be kept;
; AF, BC, DE, HL, IY are free. The argument slots belong to the callee and are used as scratch here.
;
; Registers in the loops:
;   HL  the sum, exact modulo 2^24        DE  the next weight byte
;   IY  the next activations              IX  (IXL, IXH) blocks still to do
;   C   the weight, signed                B   the activation, signed
;   carry: the weight is negative
;
; MLT multiplies unsigned 8 x 8, so each product is made of the two magnitudes (a byte holds 128) and added or
; subtracted according to the signs. MLT clears the upper byte of BC and changes no flags. BIT, CPL, INC and LD
; keep the carry, which is how the weight's sign survives until the sums. n is below 2^18 (x has to be in RAM).
;
; Cycles in program RAM (4 per byte fetched or read), int8, per multiply-add, loop cost left out:
; about 76 when both are positive or zero, about 120 when one or both are negative. Measured: README.md.

	.assume	adl=1

; One multiply-add. In: C = weight, carry = weight negative. Activation at (iy+k). Falls through when done.
.macro MAC k, id
	ld	b,(iy+\k)
	bit	7,b
	jr	nz,.Lxn\id
	jr	c,.Lwn\id
	mlt	bc			; x >= 0, w >= 0
	add	hl,bc
.Lnx\id:
.endm

; The three sign cases of MAC \id. \back is how they return: "jr .Lnx\id" in a loop, "ret" in a subroutine.
.macro TAILS id, back:vararg
.Lwn\id:				; x >= 0, w < 0 (carry set)
	ld	a,c
	cpl
	inc	a			; a = -w, carry unchanged
	ld	c,a
	ccf				; carry clear for sbc
	mlt	bc
	sbc	hl,bc
	\back
.Lxn\id:				; x < 0
	jr	c,.Lxw\id
	ld	a,b			; w >= 0, carry clear
	cpl
	inc	a
	ld	b,a
	mlt	bc
	sbc	hl,bc
	\back
.Lxw\id:				; x < 0, w < 0: the product is positive
	ld	a,b
	cpl
	inc	a
	ld	b,a
	ld	a,c
	cpl
	inc	a
	ld	c,a
	mlt	bc
	add	hl,bc
	\back
.endm

; mac1: one multiply-add with x at (iy), then IY moves on. In: C = weight, carry = weight negative.
.macro MAC1 name
\name:
	ld	b,(iy+0)
	inc	iy
	bit	7,b
	jr	nz,.Lxn\name
	jr	c,.Lwn\name
	mlt	bc
	add	hl,bc
	ret
	TAILS	\name, ret
.endm

; IX = count of blocks, given in IX; go to \none if it is zero. Afterwards "dec ixl, dec ixh" counts it down.
.macro COUNT none
	ld	a,ixl
	or	a,a
	jr	z,.Lexact\@
	inc	ixh
.Lexact\@:
	ld	a,ixh
	or	a,a
	jp	z,\none
.endm


; ---------------------------------------------------------------- int8 weights
	.section .text._wgl_dot_i8,"ax",@progbits
	.global	_wgl_dot_i8
	.type	_wgl_dot_i8,@function

.macro MAC8 k, id
	ld	a,(de)
	inc	de
	ld	c,a
	add	a,a			; carry = w < 0
	MAC	\k, \id
.endm

_wgl_dot_i8:
	ld	iy,0
	add	iy,sp
	push	ix
	ld	hl,(iy+6)
	ld	de,(iy+9)
	add	hl,de
	ex	de,hl			; DE = w + first
	ld	a,(iy+12)
	and	a,3
	push	af			; n mod 4
	srl	(iy+14)
	rr	(iy+13)
	rr	(iy+12)
	srl	(iy+14)
	rr	(iy+13)
	rr	(iy+12)
	ld	ix,(iy+12)		; blocks of 4
	ld	iy,(iy+3)		; x
	or	a,a
	sbc	hl,hl			; sum = 0
	jr	.Lstart8
	TAILS	a0, jr .Lnxa0
	TAILS	a1, jr .Lnxa1
.Lstart8:
	COUNT	.Lrest8
.Lloop8:
	MAC8	0, a0
	MAC8	1, a1
	MAC8	2, a2
	MAC8	3, a3
	lea	iy,iy+4
	dec	ixl
	jp	nz,.Lloop8
	dec	ixh
	jp	nz,.Lloop8
	jr	.Lrest8
	TAILS	a2, jr .Lnxa2
	TAILS	a3, jr .Lnxa3
.Lrest8:
	pop	af
	or	a,a
	jr	z,.Ldone8
	ld	ixh,a
.Lone8:
	ld	a,(de)
	inc	de
	ld	c,a
	add	a,a
	call	mac8
	dec	ixh
	jr	nz,.Lone8
.Ldone8:
	pop	ix
	ret
	MAC1	mac8


; ---------------------------------------------------------------- packed weights: what int4 and ternary share
; SETUP per_byte: DE = the byte that holds weight number `first`, IY = x, HL = 0. Leaves on the stack, top first:
; (B = first mod per_byte, C = how many weights come before the next byte), blocks of 4, (A = rest of 4).
.macro SETUP per_byte, shifts
	ld	iy,0
	add	iy,sp
	push	ix
	ld	a,(iy+9)
	and	a,\per_byte-1
	ld	b,a			; place of `first` in its byte
	neg
	and	a,\per_byte-1
	ld	de,0
	ld	e,a			; weights up to the next byte
	ld	hl,(iy+12)
	or	a,a
	sbc	hl,de
	jr	nc,.Lenough\@
	add	hl,de			; fewer than that in all: take n of them
	ld	e,l
	or	a,a
	sbc	hl,hl
.Lenough\@:
	ld	c,e
	ld	(iy+12),hl		; n that is left
	ld	a,l
	and	a,3
	.rept	\shifts
	srl	(iy+11)
	rr	(iy+10)
	rr	(iy+9)
	.endr
	ld	hl,(iy+6)
	ld	de,(iy+9)
	add	hl,de
	ex	de,hl			; DE = w + first / per_byte
	push	af			; rest of n
	srl	(iy+14)
	rr	(iy+13)
	rr	(iy+12)
	srl	(iy+14)
	rr	(iy+13)
	rr	(iy+12)
	ld	hl,(iy+12)
	push	hl			; blocks of 4
	push	bc
	ld	iy,(iy+3)
	or	a,a
	sbc	hl,hl
.endm

; The weights before the first byte boundary, if any; then IX = blocks.
.macro HEAD width, edge
	pop	bc
	ld	a,c
	or	a,a
	jr	z,.Lnohead\@
	ld	ixh,c
	ld	a,(de)
	inc	de
.Lskip\@:				; B >= 1 here: C > 0 only when first is inside a byte
	.rept	\width
	rrca
	.endr
	djnz	.Lskip\@
	ld	ixl,a
	call	\edge
.Lnohead\@:
	pop	ix
.endm


; ---------------------------------------------------------------- int4 weights: two in a byte, low half first
	.section .text._wgl_dot_i4,"ax",@progbits
	.global	_wgl_dot_i4
	.type	_wgl_dot_i4,@function

; A = byte with the code in its low half -> C = weight (code ^ 8) - 8, carry = negative.
.macro DECODE4
	and	a,0x0F
	xor	a,8
	sub	a,8
	ld	c,a
.endm

.macro LOW4 k, id
	ld	a,(de)
	DECODE4
	MAC	\k, \id
.endm

.macro HIGH4 k, id
	ld	a,(de)
	inc	de
	rrca
	rrca
	rrca
	rrca
	DECODE4
	MAC	\k, \id
.endm

_wgl_dot_i4:
	SETUP	2, 1
	HEAD	4, .Ledge4
	jr	.Lstart4
	TAILS	b0, jr .Lnxb0
	TAILS	b1, jr .Lnxb1
.Lstart4:
	COUNT	.Lrest4
.Lloop4:
	LOW4	0, b0
	HIGH4	1, b1
	LOW4	2, b2
	HIGH4	3, b3
	lea	iy,iy+4
	dec	ixl
	jp	nz,.Lloop4
	dec	ixh
	jp	nz,.Lloop4
	jr	.Lrest4
	TAILS	b2, jr .Lnxb2
	TAILS	b3, jr .Lnxb3
.Lrest4:
	pop	af			; 0 to 3 weights, from a byte boundary
	or	a,a
	jr	z,.Ldone4
	cp	a,3
	jr	c,.Llast4
	ld	a,(de)
	inc	de
	ld	ixl,a
	ld	ixh,2
	call	.Ledge4
	ld	a,1
.Llast4:
	ld	ixh,a
	ld	a,(de)
	ld	ixl,a
	call	.Ledge4
.Ldone4:
	pop	ix
	ret

; IXH weights (1 or more) of the byte in IXL, lowest first.
.Ledge4:
	ld	a,ixl
	DECODE4
	call	mac4
	ld	a,ixl
	rrca
	rrca
	rrca
	rrca
	ld	ixl,a
	dec	ixh
	jr	nz,.Ledge4
	ret
	MAC1	mac4


; ---------------------------------------------------------------- ternary weights: four in a byte, lowest first
	.section .text._wgl_dot_t2,"ax",@progbits
	.global	_wgl_dot_t2
	.type	_wgl_dot_t2,@function

; A = byte with the code in its lowest two bits -> C = weight (code ^ 2) - 2, carry = negative, Z = zero.
.macro DECODE2
	and	a,3
	xor	a,2
	sub	a,2
	ld	c,a
.endm

; A zero weight is skipped: ternary rows have many.
.macro MACT k, id
	DECODE2
	jr	z,.Lnx\id
	MAC	\k, \id
.endm

_wgl_dot_t2:
	SETUP	4, 2
	HEAD	2, .Ledge2
	jp	.Lstart2
	TAILS	c0, jr .Lnxc0
	TAILS	c1, jr .Lnxc1
.Lstart2:
	COUNT	.Lrest2
.Lloop2:
	ld	a,(de)
	MACT	0, c0
	ld	a,(de)
	rrca
	rrca
	MACT	1, c1
	ld	a,(de)
	rrca
	rrca
	rrca
	rrca
	MACT	2, c2
	ld	a,(de)
	inc	de
	rlca
	rlca
	MACT	3, c3
	lea	iy,iy+4
	dec	ixl
	jp	nz,.Lloop2
	dec	ixh
	jp	nz,.Lloop2
	jr	.Lrest2
	TAILS	c2, jr .Lnxc2
	TAILS	c3, jr .Lnxc3
.Lrest2:
	pop	af			; 0 to 3 weights of one byte
	or	a,a
	jr	z,.Ldone2
	ld	ixh,a
	ld	a,(de)
	ld	ixl,a
	call	.Ledge2
.Ldone2:
	pop	ix
	ret

; IXH weights (1 or more) of the byte in IXL, lowest first.
.Ledge2:
	ld	a,ixl
	DECODE2
	call	mac2
	ld	a,ixl
	rrca
	rrca
	ld	ixl,a
	dec	ixh
	jr	nz,.Ledge2
	ret
	MAC1	mac2
