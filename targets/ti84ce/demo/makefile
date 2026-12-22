# The calculator program. Needs the CE C toolchain on the PATH:  PATH="$WAGGLE_CEDEV/bin:$PATH" make
NAME = WGLDEMO
DESCRIPTION = "Waggle demo"
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz -DWGL_SUM24 -I../../../runtime
# Every runtime source, so that new ones are picked up. The inner loops are the eZ80 assembly of runtime/ez80;
# `make KERNELS=c` builds the portable C ones instead (run `make clean` when switching).
KERNELS ?= asm
EXTRA_C_SOURCES = $(wildcard ../../../runtime/*.c)
ifeq ($(KERNELS),asm)
EXTRA_C_SOURCES := $(filter-out ../../../runtime/kernels.c,$(EXTRA_C_SOURCES)) ../../../runtime/ez80/kernels.c
EXTRA_ASM_SOURCES = $(wildcard ../../../runtime/ez80/*.s)
endif

include $(shell cedev-config --makefile)
