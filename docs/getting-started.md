# Getting started

Waggle trains a model on your computer and turns it into a program in whole numbers. The same program gives the same bytes in the Python interpreter and in the C runtime.

## Install

You need Python 3.11 or newer. NumPy is the only dependency. To run models in C you also need a C compiler called `cc`.

```sh
git clone https://github.com/calelamb/waggle
cd waggle
pip install .          # or: pip install -e .   to work on Waggle itself
waggle --help
```

The distribution is called `waggle-ml`. The package you import is `waggle`.

## Train, round, compile

Save this as `tour.py` and run it with `python tour.py`. It reads small generated digits (5 by 7 pixels, moved and noisy), so nothing is downloaded.

```python
import numpy as np
import waggle as wg
from waggle import data, interp, nn, optim
from waggle.export.compile import compile as compile_model

wg.manual_seed(0)
train, test = data.digits(2000), data.digits(300, seed=1)
loader = data.DataLoader(train, batch_size=32, shuffle=True, seed=0)
model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))

def fit(model, epochs):
    opt = optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        for x, y in loader:
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()

fit(model, 6)                                        # in float
small = wg.quant.prepare(model, weights="int4")      # a copy that rounds as the runtime will
fit(small, 4)                                        # fine-tune with the rounding
wg.quant.calibrate(small, loader)                    # measure the ranges of the activations
x, y = test.arrays
program = compile_model(small, example=x[:1], argmax=True)
program.save("digits.wgl")
right = sum(interp.run(program, row)[0] == label for row, label in zip(x, y))
print(f"{right / len(y):.3f} of the test digits, in whole numbers")
```

With the seeds above this prints 0.867 on an Apple M3 Max (Python 3.12, NumPy 2.5). Another machine may differ a little, because training happens in floating point. The compiled program does not: it gives the same bytes everywhere.

## Run it in C

Add these lines to `tour.py`. The first call builds the C runtime with `cc`.

```python
from waggle.export import pack
from waggle.runtime import host

first = program.tensors[program.inputs[0]]
stored = interp.quantize_input(x[0], first.dtype, first.scale)
c = host.Model(program.to_bytes())
c.run(pack(stored, first.dtype))
print("C says", c.output()[0], "and Python says", interp.run(program, x[0])[0])
np.save("x.npy", x[:5])
```

## From the command line

```sh
waggle info digits.wgl                      # tensors, operations, sizes
waggle check digits.wgl                     # is the file accepted, in Python and in C?
waggle run digits.wgl --input x.npy --both  # five digits, both engines, compare the bytes
```

An input file with one more dimension in front, as `x.npy` here, means one call per row. A recurrent model keeps its state from one row to the next.

Before you send it anywhere:

```sh
waggle report digits.wgl                    # fits on a TI-84 Plus CE? ms per run, from measured cycles
waggle prove digits.wgl --around x.npy --flips 1   # can one wrong pixel change any of the five answers?
```

## Where to go next

- [`examples/`](../examples/README.md): digits, a next-letter model, a GRU that follows a wave, learning on the device, a proof about a thermostat, and a search for the best model in a budget.
- [Proofs](proofs.md), [fitting to a budget](fit.md), [a new chip](new-chip.md)
- [Python API](python-api.md)
- [C runtime](c-runtime.md)
- [The `.wgl` file format](file-format.md)
- [`DESIGN.md`](../DESIGN.md): the contract between the parts.
