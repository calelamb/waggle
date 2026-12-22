# Fit to a budget

"Which model is best for my chip?" `waggle.fit` answers it from your data and your budget. It builds every candidate you name, drops those that are too big or too slow before training them, trains the rest, and tells you how accurate each one is in whole numbers.

The contract is in `DESIGN.md`, section 15.

## A search

```python
from waggle import data, fit, nn

def build(config):
    h = config["hidden"]
    return nn.Sequential(nn.Linear(35, h), nn.ReLU(), nn.Linear(h, 10))

train, (x, y) = data.digits(2000), data.digits(300, seed=1).arrays
loader = data.DataLoader(train, 32, shuffle=True, seed=0)

result = fit.search(build, fit.grid(hidden=[8, 16, 24, 32], weights=["int8", "int4"]),
                    train=loader, test=(x, y), example=x[:1], device="ti84ce",
                    budget=fit.Budget(ms=30, ram=4000, file=4096), epochs=6, fine=4, seed=0)
print(result)
result.best.program.save("best.wgl")      # best is None if nothing fits
```

`examples/06_fit_to_a_budget.py` is a complete run.

## What you pass

| Argument | Meaning |
|---|---|
| `build(config)` | Returns a float `nn.Module`. It gets the config without `weights` and `keep`. |
| candidates | A list of dicts, or `fit.grid(...)` for every combination. |
| `weights` in a config | `"int8"` (default), `"int4"` or `"ternary"`. |
| `keep` in a config | Names of layers whose weights stay int8. |
| `train` | Batches of `(x, y)`. A `DataLoader`, or a list. It is read many times, so a generator is refused. |
| `test` | `(x, y)`, where `y` holds class numbers. |
| `example` | One input with a batch in front, as for `compile`. |
| `device` | What `device.report` takes. |
| `epochs`, `fine` | Passes in float, then passes with rounded weights. |
| `lr`, `seed` | Adam's rate (both phases) and the seed. |
| `learn` | `wg.export.Learn([...], lr=...)` to compile for learning on the device. |

`fit.Budget(ms=None, ram=None, file=None)` sets the time of one run, the RAM and the size of the `.wgl` file. `None` means only the device's own limits apply.

## What happens to a candidate

1. **Cost.** It is built, rounded, calibrated on one batch and compiled, without training. Time, RAM and file size depend only on shapes and dtypes. A candidate over budget stops here, with the reason. It is never trained.
2. **Training.** Float, then rounded weights, then calibration on all of `train`, then `compile`. The answers are class numbers (`argmax=True`), and the loss is cross-entropy.
3. **Accuracy.** Every test row goes through `waggle.interp.Interpreter`, from a fresh state. These are the device's answers.

Every config is checked in step 1 before anything is trained. A bad one stops the search at once.

If the untrained model does not compile, it is trained anyway. If the trained one does not compile either, its row says so.

With `learn=`, the learn memory counts as RAM. The layer names must exist in every candidate. A deeper model has its last layer under another name.

## What you get

`result.rows` has one row per candidate, in your order. A row has `config`, `accuracy` (twin), `float_accuracy`, `ms`, `label` (`measured` or `estimate`), `ram`, `file`, `fits`, `reason`, `seconds` and `program`. A candidate that was not trained has no accuracy and no program.

`result.front` holds the rows that fit and that no other row beats in accuracy, time and file size together. `result.best` is the most accurate row that fits. Ties go to the faster one, then the smaller one.

Because file size is one of the three, a small int4 or ternary model can be on the front although an int8 model is both faster and more accurate.

## Repeating a search

Each candidate is seeded from `(seed, config)`. A `DataLoader` is copied and shuffles from that seed. So the order of the candidates does not change any result, and your objects are not changed. This holds as long as `build` takes its randomness from Waggle.

## Read the numbers with care

- **`best` is picked on `test`.** Its accuracy there is a little optimistic. Keep a second set that the search never sees, and score `result.best.program` on it.
- **One seed is one draw.** Run a few seeds before you trust a gap of a few points. In the digits run below, the gain ranged from 0.3 to 5.0 points over 8 seeds.
- **Time is a model.** It is fitted to cycles measured on the emulated processor, not timed on your calculator. The table's title and `label` say what it rests on.

## An example

`python examples/06_fit_to_a_budget.py` gives 21 candidates the time that example 01's hand-picked model takes (int4, 35 -> 24 -> 10).

Measured on 22 Dec 2026. Accuracy: the integer twin on an Apple M3 Max, 300 test digits. Time: the cost model in `ti84ce.toml` of 2026-12-22 (portable C kernels, `-Oz -DWGL_SUM24 -D__TICE__=1`, emulated eZ80). These numbers change when that table changes.

| Model | Accuracy | ms | File bytes |
|---|---|---|---|
| hand-picked: (24,) int4 | 0.897 | 55.41 | 922 |
| best: (48,) int8 | 0.943 | 45.92 | 2,602 |
| (24,) int8 | 0.927 | 27.07 | 1,450 |
| (16,) int8 | 0.913 | 20.78 | 1,066 |

The same search with seeds 0 to 7, and the chosen model and the hand-picked one scored again on 3,000 digits the search never saw: the gain was -0.7 to +3.5 points, 2.6 on average. The search took about 3 s on the M3 Max.

## Not yet

Stopping weak candidates early, searching over operations, and searching over learning rates. Models with one input that answer with a class are what it covers.

## Who did this before

Hardware-aware architecture search for microcontrollers is a field: [MCUNet](https://arxiv.org/abs/2007.10319) and [MicroNAS](https://arxiv.org/abs/2310.18384), among others. Waggle claims nothing new about the search. Its table uses the device's answers, not a float stand-in, and measured cycles, not operation counts.
