# Examples

Run them from the repository root, after `pip install -e .`:

```sh
python examples/01_digits.py
```

Each one trains a small model, rounds it, compiles it to a `.wgl` file, checks that the C runtime gives the same bytes as the Python interpreter, and prints what it measured. Run them from the root as `PYTHONPATH=. python examples/...` if you haven't installed the package. `--quick` uses less data, `--out FOLDER` says where the `.wgl` goes.

| Example | Model | Shows |
|---|---|---|
| [`01_digits.py`](01_digits.py) | two linear layers, int4 (or `--weights int8`) | the whole path, accuracy on digits it never saw |
| [`02_next_letter.py`](02_next_letter.py) | embedding and causal self-attention | tokens in, a letter out, text written in whole numbers |
| [`03_sine_gru.py`](03_sine_gru.py) | a GRU | a step program: one call per time step, state in between |
| [`04_learning_on_device.py`](04_learning_on_device.py) | two linear layers, int8, both learning | the calculator learns a new handwriting; `--guard` keeps a batch only if kept digits don't get worse |
| [`05_prove_a_thermostat.py`](05_prove_a_thermostat.py) | 2 inputs → 3 classes, int8 | a proof that it never heats when the room is warm, found by refusing counterexamples and retraining; a certificate replayed without the search; every one of 65,536 inputs checked |
| [`06_fit_to_a_budget.py`](06_fit_to_a_budget.py) | 21 candidates: widths × int8, int4, ternary | the most accurate model that runs within a time budget on the TI-84 CE, with exact accuracy and measured cycles |

Measured on an Apple M3 Max (Python 3.12.5, NumPy 2.5.5), without `--quick`:

| Example | Float | Whole numbers | Simple guess | `.wgl` bytes | RAM bytes |
|---|---|---|---|---|---|
| digits, int4: accuracy | 0.903 | 0.867 | 0.100 (chance) | 922 | 59 |
| digits, int8: accuracy | 0.903 | 0.903 | 0.100 (chance) | 1450 | 59 |
| next letter: accuracy, on the text it learnt | 0.988 | 0.983 | 0.206 (commonest letter) | 5221 | 512 |
| sine wave: mean squared error | 0.0042 | 0.0050 | 0.0874 (last value again) | 2571 | 62 |

Each took under 3 seconds there. "RAM bytes" is arena plus state; the model file itself can stay in flash.
