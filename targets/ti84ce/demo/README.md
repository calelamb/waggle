# The Waggle demo on a TI-84 Plus CE

`WGLDEMO` runs a model on a set of examples on the calculator and shows how many it got right and how long one run
takes.

**Status: it builds with the CE C toolchain. It has not been run on a calculator or in an emulator with TI-OS**
(running it needs a ROM of the calculator, which this project does not use). The runtime it contains is tested on the
emulated processor by `tests/test_ez80.py`; the home-screen, AppVar and key handling in `src/main.c` are not tested.

## Build

    PATH="$WAGGLE_CEDEV/bin:$PATH" make          # gives bin/WGLDEMO.8xp

The inner loops are the eZ80 assembly of `runtime/ez80/`; `make clean` and `make KERNELS=c` builds the C ones.

## The two AppVars

| AppVar | What | Made with |
|---|---|---|
| `WGLMODEL` | the `.wgl` file | `waggle.export.ti.save_8xv(program, "WGLMODEL.8xv", "WGLMODEL")` |
| `WGLDATA` | examples and labels | `to_8xv(pack_dataset(inputs, labels), "WGLDATA")` |

Send `WGLDEMO.8xp` and both AppVars with TI Connect CE, and archive the AppVars (the program reads the model where
it lies, in flash). The program also needs the toolchain's `clibs` libraries (fileioc) on the calculator, and a way
to start assembly programs that your OS version allows.

`WGLDATA`, low byte first: `WGD1`, u16 count, u16 bytes of one input, then for each example the input bytes and one
label byte. The model needs one input of that size. A one-byte output is taken as the class (export with
`argmax=True`); otherwise the class is the place of the largest of the I8 outputs. The state is cleared before every
example.
