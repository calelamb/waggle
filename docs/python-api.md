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
- `quantize_input(value, dtype, scale)`: floating point values are divided by the scale and rounded; whole-number arrays are taken as stored numbers.

Outputs are the stored whole numbers. Multiply by `program.tensors[program.outputs[0]].scale` for real values.

## The C runtime from Python (`waggle.runtime.host`)

`Model(wgl_bytes)` opens a file with the C runtime: `.run(*input_bytes)`, `.output(i=0)`, `.step()`, `.reset()`. A refusal raises `WaggleError` with `.reason`. The runtime is built with `cc` once per process.

## Command line

`waggle info | check | run | report | pack | bench MODEL.wgl`, and `waggle COMMAND --help`. `report`, `pack` and `bench` are for the calculator target. Exit codes: 0 done; 1 refused, does not fit, or C and Python differ; 2 could not be carried out.
