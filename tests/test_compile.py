"""compile: every layer against the fake-quantized float model, refusals, and three trained models.

The limits are in steps of the output scale (1 step = one unit of the stored number).
1 step: one requant rounds (half a step) and mult is off by up to 0.4% of 127 (half a step).
2 steps: two roundings in a row, or a table that reads an already rounded value.
3 steps: HardTanh(-0.5, 0.5), whose table stretches one step of its input over up to 2 steps.
6 steps: an RNN, whose rounding errors come back through the state for 30 steps.
"""
from __future__ import annotations

import shutil
import unittest
from collections.abc import Callable

import numpy as np

import waggle as wg
from waggle import data, interp, nn, optim
from waggle.export import from_bytes, pack
from waggle.export.compile import compile
from waggle.export.lower_scale import SUM_LIMIT, ExportError, multipliers
from waggle.quant import calibrate, prepare
from waggle.tensor import Tensor, no_grad

FORMATS = ("int8", "int4", "ternary")
COLUMNS = (*FORMATS, "mixed")


def uniform(*shape: int, seed: int = 0) -> Tensor:
    return Tensor(np.random.default_rng(seed).uniform(-1, 1, shape))


def ids(count: int, length: int, top: int) -> Tensor:
    return Tensor(np.random.default_rng(1).integers(0, top, (count, length)))


def ready(model: nn.Module, x: Tensor, weights: str = "int8") -> nn.Module:
    small = calibrate(prepare(model, weights=weights), [x])
    return small.eval()


def codes(program: object) -> list[str]:
    return [op.code.name for op in program.ops]


class Agreement(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)

    def check(self, model: nn.Module, x: Tensor, steps: float) -> list[str]:
        """Compile in all formats and compare eight examples. Returns the operations."""
        for weights in FORMATS:
            small = ready(model, x, weights)
            program = compile(small, x[:1])
            scale = program.tensors[program.outputs[0]].scale
            for i in range(8):
                with no_grad():
                    wanted = small(x[i:i + 1]).data[0] / scale
                got = interp.run(program, x.data[i])
                self.assertLessEqual(float(np.abs(got - wanted).max()), steps + 0.01, f"{weights}, example {i}")
        return codes(program)

    def test_linear(self) -> None:
        self.assertEqual(self.check(nn.Linear(16, 8), uniform(16, 16), 1), ["LINEAR"])

    def test_relu_is_part_of_the_layer_before_it(self) -> None:
        model = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 8))
        self.assertEqual(self.check(model, uniform(16, 16), 2), ["LINEAR", "LINEAR"])

    def test_relu_on_an_input_is_a_requant(self) -> None:
        self.assertEqual(self.check(nn.Sequential(nn.ReLU()), uniform(8, 5), 1), ["REQUANT"])

    def test_functions_of_one_number_are_tables(self) -> None:
        for activation, steps in ((nn.Tanh(), 2), (nn.Sigmoid(), 1), (nn.GELU(), 2), (nn.HardTanh(-0.5, 0.5), 3)):
            with self.subTest(type(activation).__name__):
                found = self.check(nn.Sequential(nn.Linear(16, 8), activation), uniform(16, 16), steps)
                self.assertEqual(found, ["LINEAR", "LUT"])

    def test_convolution_pooling_flatten(self) -> None:
        model = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                              nn.Linear(36, 5))
        self.assertEqual(self.check(model, uniform(16, 6, 6, 2), 2), ["CONV2D", "MAXPOOL2D", "LINEAR"])
        self.check(nn.Conv2d(2, 4, 3, stride=2), uniform(16, 7, 7, 2), 1)

    def test_depthwise_average_dropout(self) -> None:
        model = nn.Sequential(nn.DepthwiseConv2d(3, 3, padding=1), nn.AvgPool2d(2), nn.Dropout(0.3))
        self.assertEqual(self.check(model, uniform(16, 6, 6, 3), 2), ["DWCONV2D", "AVGPOOL2D"])

    def test_embeddings(self) -> None:
        self.assertEqual(self.check(nn.Embedding(20, 8), ids(16, 6, 20), 0), ["EMBED"])
        model = nn.Sequential(nn.EmbeddingSum(20, 8), nn.ReLU(), nn.Linear(8, 4))
        self.assertEqual(self.check(model, ids(16, 6, 20), 2), ["EMBED_SUM", "LINEAR"])

    def test_self_attention_with_one_and_more_heads(self) -> None:
        for heads, projection, causal in ((1, None, False), (1, True, True), (2, None, True), (2, False, False)):
            with self.subTest(heads=heads, projection=projection, causal=causal):
                model = nn.SelfAttention(8, heads=heads, causal=causal, projection=projection)
                found = self.check(model, uniform(16, 5, 8), 2)
                self.assertEqual(found.count("SOFTMAX"), heads)
                self.assertEqual(found.count("CONCAT"), int(heads > 1))

    def test_linear_on_a_sequence_and_on_a_picture(self) -> None:
        self.check(nn.Linear(4, 3), uniform(8, 5, 4), 1)
        self.check(nn.Sequential(nn.Linear(2, 3), nn.ReLU()), uniform(8, 3, 3, 2), 1)


class Recurrent(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)

    def check(self, model: nn.Module, x: Tensor, steps: float) -> object:
        for weights in FORMATS:
            small = ready(model, x, weights)
            program = compile(small, x[:1])
            scale = program.tensors[program.outputs[0]].scale
            machine = interp.Interpreter(program)
            for i in range(3):
                machine.reset()
                with no_grad():
                    states = small(x[i:i + 1])[0].data[0] / scale
                for t in range(x.shape[1]):
                    got = machine.run(x.data[i, t])
                    self.assertLessEqual(float(np.abs(got - states[t]).max()), steps, f"{weights}, step {t}")
        return program

    def test_rnn_step_program(self) -> None:
        program = self.check(nn.RNN(3, 8), uniform(8, 30, 3), 6)
        self.assertEqual(codes(program), ["LINEAR", "LINEAR", "ADD", "LUT"])
        self.assertEqual(program.state_size, 8)

    def test_gru_step_program(self) -> None:
        program = self.check(nn.GRU(3, 8), uniform(8, 30, 3) * 3, 3)
        self.assertEqual(program.state_size, 8)
        self.assertEqual(program.tensors[program.inputs[0]].shape, (3,))

    def test_state_is_kept_between_calls_and_cleared_by_reset(self) -> None:
        x = uniform(4, 10, 2)
        machine = interp.Interpreter(compile(ready(nn.GRU(2, 4), x), x[:1]))
        first = machine.run(x.data[0, 0])
        self.assertFalse(np.array_equal(machine.run(x.data[0, 0]), first))
        machine.reset()
        np.testing.assert_array_equal(machine.run(x.data[0, 0]), first)


class Residual(nn.Module):
    """Math of its own, said with export_steps."""

    def __init__(self) -> None:
        super().__init__()
        self.first, self.second = nn.Linear(6, 6), nn.Linear(6, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.second(x + self.first(x).tanh())

    def export_steps(self, g, x):
        inner = g.tanh(g.call(self.first, x))
        return g.call(self.second, g.add(x, inner))


class Chain(nn.Module):
    """A forward of its own that only calls layers, out of the order they were made in."""

    def __init__(self) -> None:
        super().__init__()
        self.last, self.first = nn.Linear(8, 4), nn.Linear(6, 8)
        self.act = nn.Tanh()

    def forward(self, x: Tensor) -> Tensor:
        return self.last(self.act(self.first(x)))


class Hidden(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(6, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer(x) * 2


class OwnModules(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)
        self.x = uniform(16, 6)

    def test_tracing_finds_the_order(self) -> None:
        program = compile(ready(Chain(), self.x), self.x[:1])
        self.assertEqual(codes(program), ["LINEAR", "LUT", "LINEAR"])

    def test_export_steps(self) -> None:
        small = ready(Residual(), self.x)
        program = compile(small, self.x[:1])
        self.assertEqual(codes(program), ["LINEAR", "LUT", "ADD", "LINEAR"])
        scale = program.tensors[program.outputs[0]].scale
        with no_grad():
            wanted = small(self.x[:1]).data[0] / scale
        self.assertLessEqual(float(np.abs(interp.run(program, self.x.data[0]) - wanted).max()), 3)

    def test_hidden_math_is_refused_not_lost(self) -> None:
        with self.assertRaisesRegex(ExportError, "export_steps"):
            compile(ready(Hidden(), self.x), self.x[:1])

    def test_unprepared_and_uncalibrated_are_refused(self) -> None:
        with self.assertRaisesRegex(ExportError, "prepare"):
            compile(nn.Linear(6, 3), self.x[:1])
        with self.assertRaisesRegex(ExportError, "calibrate"):
            compile(prepare(nn.Linear(6, 3)), self.x[:1])

    def test_compile_leaves_the_model_as_it_was(self) -> None:
        small = ready(Chain(), self.x)
        before = small(self.x).numpy()
        compile(small, self.x[:1])
        self.assertNotIn("forward", vars(small.first))
        np.testing.assert_array_equal(small(self.x).numpy(), before)

    def test_argmax_and_file_round_trip(self) -> None:
        small = ready(Chain(), self.x)
        plain, chosen = compile(small, self.x[:1]), compile(small, self.x[:1], argmax=True)
        self.assertEqual(codes(chosen)[-1], "ARGMAX")
        again = from_bytes(chosen.to_bytes())
        for row in self.x.data[:5]:
            self.assertEqual(int(interp.run(again, row)[0]), int(interp.run(plain, row).argmax()))


class Sums(unittest.TestCase):
    def test_multipliers_are_close(self) -> None:
        for ratio in (1e-6, 0.0123, 1.0, 100.0):
            shift, (mult,) = multipliers([ratio], "x")
            self.assertTrue(1 <= shift <= 30 and 1 <= mult <= 255)
            self.assertLess(abs(mult / 2**shift - ratio) / ratio, 0.004)

    def wide(self, inputs: int) -> tuple[nn.Module, Tensor]:
        """Every weight is as large as the largest, the worst case for the sum."""
        model = nn.Linear(inputs, 2)
        model.weight.data = np.ones_like(model.weight.data)
        return model, Tensor(np.ones((2, inputs)))

    def test_int8_weights_are_made_coarser_to_fit(self) -> None:
        model, x = self.wide(400)
        program = compile(ready(model, x), x[:1])
        weight = program.tensors[program.ops[0].inputs[1]]
        stored = np.frombuffer(program.weights[:weight.nbytes], np.int8).reshape(weight.shape)
        self.assertLess(int(stored.max()), 127)
        self.assertLessEqual(int(np.abs(stored.astype(int)).sum(axis=1).max()) * 127, SUM_LIMIT)
        np.testing.assert_allclose(interp.run(program, x.data[0]), 127, atol=2)

    def test_too_wide_is_refused_with_the_numbers(self) -> None:
        for inputs, weights in ((2000, "int8"), (40000, "ternary")):
            model, x = self.wide(inputs)
            with self.assertRaisesRegex(ExportError, r"(?s)Linear.*4,194,303.*products"):
                compile(ready(model, x, weights), x[:1])

    def test_attention_that_is_too_wide_is_refused(self) -> None:
        x = uniform(2, 3, 300)
        with self.assertRaisesRegex(ExportError, "more heads"):
            compile(ready(nn.SelfAttention(300), x), x[:1])

TEXT = ("the bee dances to show the way to the flowers. the other bees watch the dance and then they fly. "
        "a small machine can learn a small trick, and a small trick is enough to be useful. ")
TABLE: list[str] = []


class Waves(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn, self.head = nn.GRU(1, 12), nn.Linear(12, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.rnn(x)[0])


def fit(model: nn.Module, loader: data.DataLoader, loss: Callable, epochs: int, lr: float) -> nn.Module:
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            value = loss(model(x), y)
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
    return model.eval()


def c_model(program: object) -> object:
    """The C runtime, if there is a compiler here."""
    if shutil.which("cc") is None:
        return None
    from runtime import host

    return host.Model(program.to_bytes())


class Trained(unittest.TestCase):
    """Real training, then the programs in all formats. The limits are below what was measured on an M3 Max."""

    def setUp(self) -> None:
        wg.manual_seed(0)

    def outputs(self, program: object, x: np.ndarray, sequence: bool) -> np.ndarray:
        """Real values of the program's outputs; C has to give the same bytes on the first examples."""
        machine, other = interp.Interpreter(program), c_model(program)
        inp, out = program.tensors[program.inputs[0]], program.outputs[0]
        found = []
        for i, example in enumerate(x):
            machine.reset()
            if other and i < 3:
                other.reset()
            steps = []
            for part in example if sequence else (example,):
                steps.append(machine.run(part) * program.tensors[out].scale)
                if other and i < 3:
                    stored = interp.quantize_input(part, inp.dtype, inp.scale).reshape(inp.shape)
                    other.run(pack(stored, inp.dtype))
                    self.assertEqual(other.output(), machine.tensor_bytes(out), "C and Python differ")
            found.append(steps if sequence else steps[0])
        return np.array(found)

    def formats(self, name: str, model: nn.Module, train: object, test: object, loss: Callable,
                score: Callable, epochs: tuple[int, int], lr: float) -> dict[str, float]:
        """Train in float, then fine-tune and measure each format. "mixed" is ternary with the last layer int8."""
        loader = data.DataLoader(train, 32, shuffle=True, seed=0)
        fit(model, loader, loss, epochs[0], lr)
        x, y = test.arrays
        with no_grad():
            found = {"float": score(model(Tensor(x)).data, y)}
        last = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
        for column in COLUMNS:
            weights, keep = ("ternary", [last]) if column == "mixed" else (column, [])
            small = calibrate(prepare(model, weights=weights, keep=keep), loader)
            fit(small, loader, loss, epochs[1], lr)
            calibrate(small, loader).eval()
            program = compile(small, x[:1])
            found[column] = score(self.outputs(program, x, isinstance(model, Waves)), y)
            found[f"{column} bytes"] = len(program.to_bytes())
        TABLE.append(f"{name:28s}" + "".join(f"{found[k]:9.4f}" for k in ("float", *COLUMNS))
                     + "   " + "/".join(str(found[f"{c} bytes"]) for c in COLUMNS))
        return found

    def classify(self, name: str, model: nn.Module, train: object, test: object, epochs: tuple[int, int],
                 lr: float, limits: tuple[float, ...]) -> None:
        """limits: float, int8, int4, ternary, mixed."""
        found = self.formats(name, model, train, test, nn.functional.cross_entropy,
                             lambda out, y: float((out.argmax(1) == y).mean()), epochs, lr)
        for key, limit in zip(("float", *COLUMNS), limits, strict=True):
            self.assertGreaterEqual(found[key], limit, key)

    def test_digits_with_linear_layers(self) -> None:
        model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
        self.classify("digits, Linear", model, data.digits(2000), data.digits(300, seed=1), (6, 4), 1e-2,
                      (0.87, 0.87, 0.86, 0.68, 0.80))

    def test_digits_with_a_convolution(self) -> None:
        model = nn.Sequential(nn.Conv2d(1, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                              nn.Linear(36, 10))
        self.classify("digits, Conv2d", model, data.digits(2000, images=True),
                      data.digits(300, seed=1, images=True), (6, 4), 2e-2, (0.85, 0.86, 0.82, 0.55, 0.75))

    def test_text_with_a_sum_of_embeddings(self) -> None:
        windows = data.text_windows(TEXT, 8)
        size = len(windows.vocab)
        model = nn.Sequential(nn.EmbeddingSum(size, 48), nn.ReLU(), nn.Linear(48, size))
        self.classify("next letter, EmbeddingSum", model, windows, windows, (30, 8), 1e-2,
                      (0.83, 0.83, 0.81, 0.68, 0.83))

    def test_text_with_self_attention(self) -> None:
        windows = data.text_windows(TEXT, 8)
        size = len(windows.vocab)
        model = nn.Sequential(nn.Embedding(size, 16), nn.SelfAttention(16, causal=True), nn.Flatten(),
                              nn.Linear(128, size))
        self.classify("next letter, SelfAttention", model, windows, windows, (30, 8), 1e-2,
                      (0.95, 0.95, 0.95, 0.93, 0.93))

    def test_sines_with_a_gru_step_program(self) -> None:
        found = self.formats("sines, GRU (mean sq. error)", Waves(), data.sines(400, 20),
                             data.sines(50, 20, seed=1), nn.functional.mse_loss,
                             lambda out, y: float(((out - y) ** 2).mean()), (15, 4), 2e-2)
        for key, limit in zip(("float", *COLUMNS), (0.008, 0.008, 0.009, 0.015, 0.02), strict=True):
            self.assertLessEqual(found[key], limit, key)


def tearDownModule() -> None:
    if TABLE:
        head = f"{'':28s}" + "".join(f"{k:>9s}" for k in ("float", *COLUMNS))
        head += "   .wgl bytes, same order without float"
        print("\n".join(["", head, *TABLE]))


if __name__ == "__main__":
    unittest.main()
