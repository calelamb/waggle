# The calculator program. Needs the CE C toolchain on the PATH:  PATH="$WAGGLE_CEDEV/bin:$PATH" make
NAME = WGLDEMO
DESCRIPTION = "Waggle demo"
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz -DWGL_SUM24 -I../../../runtime
# Every runtime source, so that new ones are picked up.
EXTRA_C_SOURCES = $(wildcard ../../../runtime/*.c)

include $(shell cedev-config --makefile)
