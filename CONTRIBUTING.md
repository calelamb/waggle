# Contributing

Thanks for looking. Waggle is small on purpose: small enough to read in an evening.

## Set up and test

```sh
pip install -e .
make test        # all tests (python -m unittest discover -s tests)
make c           # the C runtime with -std=c99 -Wall -Wextra -Werror -pedantic
make examples
```

You need Python 3.11 or newer, NumPy and a C compiler called `cc`. Tests that need something you don't have are skipped, not failed.

A longer comparison of Python and C:

```sh
python tests/test_runtime.py --programs 50000 --size 3
```

## Rules

- **The C runtime** is C99: no heap, no floating point, no recursion, no globals that change. It compiles with the strict flags without a warning.
- **Same bytes.** Every operation exists in the Python interpreter (`waggle/interp.py`) and in C, and the two give the same bytes. A new operation needs both, a hand case in `tests/opcases.py` and random programs in `tests/randprog.py`.
- **Refuse, don't guess.** A file that is wrong is turned away with a reason, in Python and in C alike.
- **Numbers are measured.** A number in the documents comes from a run, and says on which machine. An estimate is called an estimate.
- **Predictions first.** If you test an idea, write what you expect in `LAB.md` before the run, and don't edit it afterwards.
- **The design is the contract.** If `DESIGN.md` is wrong or silent, change it first, then the code.
- **NumPy is the only dependency.**
- Never commit the CE toolchain, an emulator or a ROM.

## Style

Short functions, small files, plain English in docstrings and documents. Tests use `unittest` from the standard library, one file per module.

## Sending a change

Open an issue first if it is large. Keep a pull request to one thing. Commit messages start with `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`, `ci:` or `chore:`.

By contributing you agree that your work is released under the MIT license.
