# Examples

Run them from the repository root, after `pip install -e .`:

```sh
python examples/01_digits.py
```

Each one trains a small model, rounds it, compiles it to a `.wgl` file, checks that the C runtime gives the same bytes as the Python interpreter, and prints what it measured. `--quick` uses less data, `--out FOLDER` says where the `.wgl` goes.

| Example | Model | Shows |
|---|---|---|
| [`01_digits.py`](01_digits.py) | two linear layers, int4 (or `--weights int8`) | the whole path, accuracy on digits it never saw |
| [`02_next_letter.py`](02_next_letter.py) | embedding and causal self-attention | tokens in, a letter out, text written in whole numbers |
| [`03_sine_gru.py`](03_sine_gru.py) | a GRU | a step program: one call per time step, state in between |

Number 04 is kept for learning on the device.

Measured on an Apple M3 Max (Python 3.12.5, NumPy 2.5.5), without `--quick`:

| Example | Float | Whole numbers | Simple guess | `.wgl` bytes | RAM bytes |
|---|---|---|---|---|---|
| digits, int4: accuracy | 0.903 | 0.867 | 0.100 (chance) | 922 | 59 |
| digits, int8: accuracy | 0.903 | 0.903 | 0.100 (chance) | 1450 | 59 |
| next letter: accuracy, on the text it learnt | 0.988 | 0.983 | 0.206 (commonest letter) | 5221 | 512 |
| sine wave: mean squared error | 0.0042 | 0.0050 | 0.0874 (last value again) | 2571 | 62 |

Each took under 3 seconds there. "RAM bytes" is arena plus state; the model file itself can stay in flash.
