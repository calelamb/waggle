# Python API

What you can use today. The package is `waggle`, usually imported as `wg`.

## Tensor and autograd (`waggle`)

`wg.Tensor(data, requires_grad=False, dtype=np.float32)` holds a floating point NumPy array and remembers how it was made.

| | |
|---|---|
| Gradients | `.backward(gradient=None)`, `.grad` |
| Values | `.data`, `.item()`, `.numpy()` (a copy), `.detach()`, `.shape`, `.ndim`, `.size`, `.dtype` |
| Operators | `+ - * / ** @`, unary `-`, indexing; broadcasting as in NumPy |
| Shapes | `.reshape(...)`, `.transpose(dim0=-2, dim1=-1)`, `.permute(*dims)`, `.T` (last two swapped) |
| Math | `.exp() .log() .sqrt() .abs() .tanh() .sigmoid() .relu() .clip(low, high)` |
| Reductions | `.sum(dim=None, keepdim=False)`, `.mean(...)`, `.max(dim, keepdim)`, `.argmax(dim)` (returns NumPy), `.softmax(dim=-1)`, `.log_softmax(dim=-1)` |

Also: `wg.zeros(*shape)`, `wg.ones(*shape)`, `wg.rand(*shape)`, `wg.randn(*shape)`, `wg.manual_seed(seed)`, `wg.generator()`, `with wg.no_grad():` (or `@wg.no_grad()`), `wg.is_grad_enabled()`.

`wg.save(module_or_state_dict, path)` writes the weights as `.npz`. `wg.load(path)` reads them back as a dict, without pickle.

## Modules and layers (`waggle.nn`)

Subclass `nn.Module`, call `super().__init__()`, assign parameters and layers as attributes and write `forward`.

`Module` has `parameters()`, `named_parameters()`, `modules()`, `named_modules()`, `children()`, `named_children()`, `train(mode=True)`, `eval()`, `zero_grad()`, `astype(dtype)`, `state_dict()`, `load_state_dict(state)`. `nn.Parameter(data)` is a tensor that is trained.

| Layer | Input | Exported as |
|---|---|---|
| `Linear(in_features, out_features, bias=True)` | `[..., in]` | `LINEAR` |
| `Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)` | `[batch, height, width, channels]` | `CONV2D` |
| `DepthwiseConv2d(channels, kernel_size, stride=1, padding=0, bias=True)` | the same | `DWCONV2D` |
| `MaxPool2d(kernel_size, stride=None)`, `AvgPool2d(...)` | the same | `MAXPOOL2D`, `AVGPOOL2D` |
| `Embedding(num_embeddings, embedding_dim)` | ids `[batch, time]` | `EMBED` |
| `EmbeddingSum(num_embeddings, embedding_dim)` | ids `[batch, time]` | `EMBED_SUM` |
| `SelfAttention(dim, heads=1, causal=False, projection=None)` | `[batch, time, dim]` | `LINEAR`, `MATMUL`, `SOFTMAX`, `WSUM`, `CONCAT` |
| `RNN(input_size, hidden_size)`, `GRU(...)` | `[batch, time, input]` | a step program, one call per time step |
| `ReLU()` | any | part of the layer before it, or `REQUANT` |
| `Tanh()`, `Sigmoid()`, `GELU()`, `HardTanh(min_val=-1, max_val=1)` | any | `LUT` |
| `Flatten()`, `Dropout(p=0.5)` | any | no operation |
| `Sequential(*layers)` | | its layers |

`RNN` and `GRU` return `(all_states, last_state)` and have `step(x, state=None)` for one moment. Images are `[batch, height, width, channels]`, because that is how the runtime reads them.

## Functions and losses (`waggle.nn.functional`, the same as `waggle.functional`)

`relu`, `tanh`, `sigmoid`, `gelu`, `hardtanh(x, min_val, max_val)`, `softmax(x, dim=-1)`, `log_softmax`, `matmul(a, b)`, `concat(tensors, dim=0)`, `stack(tensors, dim=0)`, `dropout(x, p=0.5, training=True)`, `linear(x, weight, bias=None)`, `conv2d(x, weight, bias, stride, padding)`, `depthwise_conv2d(...)`, `max_pool2d(x, size, stride)`, `avg_pool2d(...)`, `embedding(ids, table)`, `embedding_sum(ids, table)`.

Losses, each with `reduction="mean"` (or `"sum"`, `"none"`): `cross_entropy(logits, classes)`, `mse_loss(prediction, target)`, `bce_with_logits(logits, target)`.

## Optimizers (`waggle.optim`)

| | |
|---|---|
| `SGD(parameters, lr, momentum=0.0, weight_decay=0.0)` | `.zero_grad()`, `.step()` |
| `Adam(parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)` | the same |
| `AdamW(..., weight_decay=0.01)` | decay applied to the weights directly |
| `Mezo(parameters, lr=1e-3, eps=1e-3, seed=0)` | no backward pass: `loss = opt.step(closure)`, the closure returns the loss |
| `StepLR(optimizer, step_size, gamma=0.1)`, `CosineLR(optimizer, total_steps, min_lr=0.0)` | `.step()` |
| `clip_grad_norm(parameters, max_norm)` | returns the old length |

## Data (`waggle.data`)

`Dataset` (give it `__len__` and `__getitem__`), `TensorDataset(*arrays)` (`.arrays` holds them), `DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False, seed=None)`.

Small sets that are generated on the spot: `digits(count=1000, noise=0.03, shift=1, seed=0, images=False)`, `spirals(count=300, classes=3, noise=0.02, seed=0)`, `sines(count=200, length=20, noise=0.0, seed=0)`, `text_windows(text, context)` (with `.vocab`, `.encode(text)`, `.decode(ids)`).

## Quantization (`waggle.quant`, also `wg.quant`)

- `prepare(model, weights="int8", keep=(), observer="max", percentile=99.9)` returns a copy that computes with rounded weights and activations. `weights` is `"int8"`, `"int4"` or `"ternary"`. `keep` names layers whose weights stay int8. Embedding tables are always int8. `observer` is `"max"` or `"percentile"`.
- `calibrate(model, loader, batches=None)` measures all activation ranges anew. The loader gives inputs or `(input, target)` pairs.
- `freeze(model)` keeps the measured ranges while training goes on.
- `quantize_weight(array, kind)` returns `(whole numbers, scale)`.

## Compile and files (`waggle.export`, also `wg.export`)

```python
from waggle.export.compile import compile as compile_model
```

`compile_model(model, example, name="model", argmax=False)` takes a prepared and calibrated model and one example input with a batch in front (a tuple for several inputs). It returns a `Program`. `argmax=True` makes the program answer with class numbers. A model with an `RNN` or `GRU` becomes a step program. If something can't be exported, it raises `waggle.export.lower_scale.ExportError` with the reason.

A module with math of its own between its layers says it in `export_steps(self, g, *values)`, using `g.call(layer, v)`, `g.add`, `g.mul`, `g.concat`, `g.relu`, `g.tanh`, `g.sigmoid`, `g.apply(function, v, scale)`, `g.requant`, `g.reshape`, `g.rows` and `g.argmax`.

From `waggle.export`: `Program` (`.to_bytes()`, `.save(path)`, `.tensors`, `.ops`, `.inputs`, `.outputs`, `.arena_size`, `.state_size`, `.weights`), `from_bytes(data)`, `load(path)`, `to_bytes(program)`, `validate(program)`, `FormatError` (with `.reason`, a `Reason`), `pack(values, dtype)` and `unpack(data, dtype, shape)` for the stored bytes, `assemble(...)` to build a program by hand, `Tensor`, `Operation`, `DType`, `Kind`, `Op`.

## The interpreter (`waggle.interp`, also `wg.interp`)

The reference for the C runtime.

- `run(program, *inputs, trace=None)` runs once with an empty state.
- `Interpreter(program)` keeps the state: `.run(*inputs)`, `.reset()`, `.tensor_bytes(index)`, `.read(index)`.
- Learning, the same bytes as the C runtime's: `.learn_start()`, `.learn_resume(block)`, `.learn(target)` after a run, `.learn_guarded(batch_inputs, batch_targets, kept_inputs, kept_targets)`, `.learn_block()`, `.steps`, `.skipped`, `.receipt`.
- `quantize_input(value, dtype, scale)`: floating point values are divided by the scale and rounded; whole-number arrays are taken as stored numbers.

Outputs are the stored whole numbers. Multiply by `program.tensors[program.outputs[0]].scale` for real values.

## Learning on the device (`waggle.learn`, `waggle.export.Learn`)

`compile_model(..., learn=Learn(["0", "2"], lr=0.01))` lets the named LINEAR layers (names as in `named_modules`) learn on the device. `with_learned(program, block)` from `waggle.export` gives a program with the learned weights frozen in. `waggle.learn.verify(program, block, inputs, targets)` replays a log and returns `Verdict(same, steps, first_difference)`; `waggle.learn.Log` collects one. DESIGN.md, sections 11 and 13.

## Will it fit? (`waggle.device`, also `wg.device`)

`report(program, device="ti84ce", extra_ram=0)` returns a `Report`: cycles and ms per operation and in all, RAM and file bytes against the device's limits, `fits`, and how good the cost model is. `device` is a known name (`devices()` lists them) or the path of a table written by `waggle probe read`.

## Proofs (`waggle.prove`, also `wg.prove`)

`prove(program, domain, property, state="fresh", seconds=60, nodes=100_000, enumerate_below=4096)` returns a `Verdict` with `status` ("proved", "false" or "unknown"), `counterexample`, `certificate`, `points`, `nodes` and `seconds`. Sets: `Box(lo, hi)`, `Box.around(program, x, eps)`, `Box.all(program)`, `Points(arrays)`, `Points.flips(x, k, low, high)`. Properties: `Class(c)`, `Never(c)`, `Range(lo, hi, output=0)`, `Where(fn)`. `check(program, domain, property, certificate)` replays a proof; `bounds(program, box)` and `evaluate(program, batch)` are the two parts it trusts. See [proofs](proofs.md).

## The best model for a budget (`waggle.fit`, also `wg.fit`)

`search(build, candidates, train=, test=, example=, epochs=, fine=, device="ti84ce", budget=Budget(ms=, ram=, file=), lr=1e-2, seed=0, learn=None, holdout=None)` returns a `Result` with `rows`, `front` and `best`; each row has its compiled `program`. `grid(**lists)` makes the candidates. See [fitting to a budget](fit.md).

`learning(model, example, layers=, new=, rehearse=, new_test=, keep_test=, rates=(0.05, 0.02, 0.01), mixes=((1, 2), (1, 1)), passes=3, most_forgotten=0.03, argmax=False, streams=1, folds=0, bound="worst", least_gained=None, seed=0)` tries how the device should learn: every rate with every mix of rehearsed examples (`mix(new, rehearse, rehearsed, per_new)` builds the stream) and every count in `passes` (one run gives them all), on the twin. A rate may be a tuple, one per pass (`per_pass`). `folds=k` adds k streams from parts of the samples that share none (`folds`); `streams=k` adds resamples (`resample`). Each `LearnRow` has `gains` and `losses` on every stream (the samples as given first), `forgets` (what the row is judged by), `programs` and the learn memory `block` the device will hold after the samples as given, byte for byte. `bound="pooled"` keeps a row if its loss on the samples plus 1.645 times the spread of the other streams' losses, pooled over all rows, is within `most_forgotten`; `"worst"` and `"predict"` (`prediction_bound`) are the earlier rules. `least_gained` also asks a gain on the new kind, on the samples as given. `best` gains most there among the rows kept, or is None. DESIGN.md, section 17, gives the recommended call and what it was measured to keep.

## A new chip (`waggle.probe`)

`make.write_project(folder, samples=30, seed=0, repeat=5, ram=16384)` writes the C project; `read.parse(text)` and `read.table(log, name, ram=, file=, title=)` turn its output into a device table. The command line does the same. See [a new chip](new-chip.md).

## The C runtime from Python (`waggle.runtime.host`)

`Model(wgl_bytes)` opens a file with the C runtime: `.run(*input_bytes)`, `.output(i=0)`, `.step()`, `.reset()`. A refusal raises `WaggleError` with `.reason`. The runtime is built with `cc` once per process.

## Command line

`waggle info | check | run | report | pack | bench | learned | prove MODEL.wgl`, `waggle probe make|read`, and `waggle COMMAND --help`. `pack` and `bench` are for the calculator target. `prove` exits 0 if everything was proved, 1 if anything was refuted, 3 if anything is unknown. Exit codes: 0 done; 1 refused, does not fit, or C and Python differ; 2 could not be carried out.
