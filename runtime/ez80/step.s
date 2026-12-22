; int24 wgl_dot_step(const int8_t *x, uint24 step, const uint8_t *w, uint8_t wtype, uint24 first, uint24 n);
; Sum of x[i * step] * w[first + i]: depthwise convolution and weighted sums. See runtime/kernels.h.
;
; It gathers the activations, a few at a time, into a buffer on the stack and calls the dot product of dot.s for
; the weight type. One loop to get right instead of three, for about 30 cycles more per multiply-add than a dot
; product. Calling convention: see dot.s. IX is the frame pointer here and is restored.

	.assume	adl=1

.equ	CHUNK, 32			; activations gathered per call; also the stack the buffer takes
.equ	LOCALS, CHUNK+6
.equ	SUM, -3				; (ix + ...) locals
.equ	COUNT, -6			; activations in the buffer
.equ	BUFFER, -LOCALS

	.section .text._wgl_dot_step,"ax",@progbits
	.global	_wgl_dot_step
	.type	_wgl_dot_step,@function
_wgl_dot_step:
	push	ix
	ld	ix,0
	add	ix,sp			; x ix+6, step ix+9, w ix+12, wtype ix+15, first ix+18, n ix+21
	ld	hl,-LOCALS
	add	hl,sp
	ld	sp,hl
	or	a,a
	sbc	hl,hl
	ld	(ix+SUM),hl
.Lchunk:
	ld	bc,(ix+21)		; n left
	ld	hl,CHUNK
	or	a,a
	sbc	hl,bc			; carry: n > CHUNK
	jr	c,.Lfull
	ld	a,c			; the rest, 0 to CHUNK
	or	a,a
	jr	z,.Ldone
	jr	.Lsized
.Lfull:
	ld	a,CHUNK
.Lsized:
	or	a,a
	sbc	hl,hl
	ld	l,a
	ld	(ix+COUNT),hl
	ex	de,hl			; DE = count
	ld	hl,(ix+21)
	or	a,a
	sbc	hl,de
	ld	(ix+21),hl		; n -= count

	ld	iy,0
	add	iy,sp			; SP points at the buffer
	ld	hl,(ix+6)		; x
	ld	bc,(ix+9)		; step
	ld	d,a			; count
.Lgather:
	ld	a,(hl)
	ld	(iy+0),a
	inc	iy
	add	hl,bc
	dec	d
	jr	nz,.Lgather
	ld	(ix+6),hl

	ld	hl,(ix+COUNT)
	push	hl			; n
	ld	hl,(ix+18)
	push	hl			; first
	ld	hl,(ix+12)
	push	hl			; w
	ld	hl,BUFFER
	lea	de,ix+0
	add	hl,de
	push	hl			; x
	ld	a,(ix+15)
	cp	a,4			; WGL_I4
	jr	z,.Lint4
	cp	a,5			; WGL_T2
	jr	z,.Lternary
	call	_wgl_dot_i8
	jr	.Lcalled
.Lint4:
	call	_wgl_dot_i4
	jr	.Lcalled
.Lternary:
	call	_wgl_dot_t2
.Lcalled:
	pop	de
	pop	de
	pop	de
	pop	de
	ld	de,(ix+SUM)
	add	hl,de
	ld	(ix+SUM),hl
	ld	hl,(ix+18)
	ld	de,(ix+COUNT)
	add	hl,de
	ld	(ix+18),hl		; first += count
	jp	.Lchunk
.Ldone:
	ld	hl,(ix+SUM)
	ld	sp,ix
	pop	ix
	ret
