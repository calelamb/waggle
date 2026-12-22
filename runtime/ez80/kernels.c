/* kernels.c for a build that links the assembly beside this file.
 *
 * The functions the assembly provides get another name here, so that the portable C of them is compiled but not
 * called (the linker drops it) and the assembly can take the real names. Everything else stays C. Compile this
 * file instead of ../kernels.c, and assemble and link every .s file in this folder. See README.md.
 */
#ifndef WGL_SUM24
#error "the eZ80 assembly returns 24-bit sums in HL: build with -DWGL_SUM24"
#endif

#define wgl_dot_i8 wgl_dot_i8_portable
#define wgl_dot_i4 wgl_dot_i4_portable
#define wgl_dot_t2 wgl_dot_t2_portable
#define wgl_dot_step wgl_dot_step_portable
#define wgl_requant wgl_requant_portable
#define wgl_requant_row wgl_requant_row_portable

#include "../kernels.c"
