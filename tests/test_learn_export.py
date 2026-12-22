"""compile(..., learn=Learn(...)): the trainable layers as the runtime wants them, the integer steps for the float
rate, refusals, and a head that really learns on the device."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import waggle as wg  # noqa: E402
from runtime import host  # noqa: E402
from waggle import data, interp, nn, optim  # noqa: E402
from waggle.export import (DType, ExportError, Kind, Learn, Op, compile, from_bytes, pack, unpack,  # noqa: E402
                           with_learned)
from waggle.quant import calibrate, prepare  # noqa: E402
from waggle.tensor import Tensor  # noqa: E402


def trained_on_digits() -> tuple[nn.Module, data.DataLoader, np.ndarray]:
    wg.manual_seed(0)
    model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
    train = data.digits(2000)
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(6):
        for x, y in loader:
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval(), loader, train.arrays[0]


def ready(model: nn.Module, loader: data.DataLoader, weights: str = "int8") -> nn.Module:
    return calibrate(prepare(model, weights=weights), loader).eval()


def spoiled(model: nn.Module) -> nn.Module:
    """The last layer pushed off: noise on its weights, as large as they are."""
    head = model[2]
    rng = np.random.default_rng(1)
    head.weight.data = head.weight.data + rng.normal(0, np.abs(head.weight.data).std() * 1.5,
                                                     head.weight.shape).astype(np.float32)
    return model


def accuracy(program: object, block: bytes | None, x: np.ndarray, y: np.ndarray) -> float:
    machine = interp.Interpreter(program)
    if block is not None:
        machine.learn_resume(block)
    return float(np.mean([machine.run(row).argmax() == label for row, label in zip(x, y)]))


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.loader, cls.sample = trained_on_digits()

    def test_a_spoiled_head_learns_again_in_c_and_python(self) -> None:
        small = ready(self.model, self.loader)
        spoiled(small)
        calibrate(small, self.loader).eval()
        new, held_out = data.digits(600, seed=5), data.digits(400, seed=9)
        for layers in (["2"], ["0", "2"]):
            with self.subTest(layers=layers):
                program = compile(small, Tensor(self.sample[:1]), learn=Learn(layers, lr=0.05))
                self.assertEqual(len(program.learn), len(layers))
                twin, model = interp.Interpreter(program), host.Model(program.to_bytes())
                twin.learn_start()
                model.learn_start()
                before = accuracy(program, None, *held_out.arrays)
                inp = program.tensors[program.inputs[0]]
                for x, y in zip(*new.arrays):
                    twin.run(x)
                    model.run(pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype))
                    self.assertEqual(model.output(), twin.tensor_bytes(program.outputs[0]))
                    twin.learn(int(y))
                    model.learn(int(y))
                    self.assertEqual(model.learn_block(), twin.learn_block())
                after = accuracy(program, twin.learn_block(), *held_out.arrays)
                print(f"\n  learning {layers}: held-out accuracy {before:.4f} -> {after:.4f}, "
                      f"{twin.skipped} rows skipped")
                self.assertGreater(after, before + 0.15)
                self.assertGreater(after, 0.75)
                learned = with_learned(program, twin.learn_block())
                self.assertEqual(accuracy(from_bytes(learned.to_bytes()), None, *held_out.arrays), after)

    def test_what_a_trainable_layer_looks_like(self) -> None:
        model = nn.Sequential(nn.Linear(35, 12), nn.ReLU(), nn.Linear(12, 10, bias=False))
        small = ready(model, self.loader, "ternary")
        program = compile(small, Tensor(self.sample[:1]), argmax=True, learn=Learn(["2"], lr=0.05))
        record = program.learn[0]
        op = program.ops[record.op]
        weights, bias = (program.tensors[i] for i in op.inputs[1:])
        self.assertEqual((weights.dtype, bias.dtype, bias.shape), (DType.I8, DType.I24, (10,)))
        self.assertEqual(program.tensors[program.ops[0].inputs[1]].dtype, DType.T2)    # the frozen one stays
        self.assertFalse(unpack(program.weights[bias.offset:bias.offset + bias.nbytes], bias.dtype, bias.shape).any())
        self.assertEqual(program.ops[-1].code, Op.ARGMAX)
        table = program.tensors[record.table]
        values = unpack(program.weights[table.offset:table.offset + 256], table.dtype, table.shape)
        self.assertEqual((table.kind, values[0]), (Kind.WEIGHTS, 255))
        self.assertTrue(np.all(np.diff(values) <= 0))
        self.assertEqual((record.back_mult, record.back_shift), (0, 0))

    def test_the_steps_stand_for_the_float_rate(self) -> None:
        program = compile(ready(self.model, self.loader), Tensor(self.sample[:1]), learn=Learn(["0", "2"], lr=0.05))
        first, last = program.learn
        x0, w0 = (program.tensors[i] for i in program.ops[first.op].inputs[:2])
        x1, w1 = (program.tensors[i] for i in program.ops[last.op].inputs[:2])
        gradient_scale = w1.scale * (1 << last.back_shift) / last.back_mult
        for r, x, w, scale in ((last, x1, w1, 1.0), (first, x0, w0, gradient_scale)):
            self.assertAlmostEqual(r.w_mult / 2**r.w_shift / (0.05 * 256 * scale * x.scale / (127 * w.scale)), 1,
                                   delta=0.02)
            self.assertAlmostEqual(r.b_mult / 2**r.b_shift / (0.05 * scale / (127 * x.scale * w.scale)), 1,
                                   delta=0.02)

    def test_a_head_of_zeros_can_learn(self) -> None:
        model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
        model[0].weight.data, model[0].bias.data = self.model[0].weight.data, self.model[0].bias.data
        model[2].weight.data = np.zeros_like(model[2].weight.data)
        model[2].bias.data = np.zeros_like(model[2].bias.data)
        program = compile(ready(model, self.loader), Tensor(self.sample[:1]), learn=Learn(["2"], lr=0.05))
        twin = interp.Interpreter(program)
        twin.learn_start()
        for x, y in zip(*data.digits(600, seed=5).arrays):
            twin.run(x)
            twin.learn(int(y))
        found = accuracy(program, twin.learn_block(), *data.digits(400, seed=9).arrays)
        print(f"\n  a head from zero: held-out accuracy {found:.4f}")
        self.assertGreater(found, 0.65)


class Refusals(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)
        self.x = Tensor(np.random.default_rng(0).uniform(-1, 1, (16, 8)))

    def refuse(self, model: nn.Module, learn: Learn, words: str, x: Tensor | None = None) -> None:
        x = self.x if x is None else x
        with self.assertRaisesRegex(ExportError, words):
            compile(calibrate(prepare(model), [x]).eval(), x[:1], learn=learn)

    def test_layers_that_can_not_learn(self) -> None:
        model = nn.Sequential(nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 4))
        self.refuse(model, Learn(["nothing"], 0.05), "no layer 'nothing'")
        self.refuse(model, Learn(["1"], 0.05), "only nn.Linear")
        self.refuse(model, Learn(["0"], 0.05), "not at the end")
        tanh = nn.Sequential(nn.Linear(8, 6), nn.Tanh(), nn.Linear(6, 4))
        self.refuse(tanh, Learn(["0", "2"], 0.05), "only a ReLU")
        self.refuse(nn.Sequential(nn.Linear(8, 4), nn.ReLU()), Learn(["0"], 0.05), "not at the end")
        wide = nn.Sequential(nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 300))
        self.refuse(wide, Learn(["0", "2"], 0.05), "at most 256")
        self.refuse(model, Learn(["0", "2"], 0.05), "1-D", Tensor(np.zeros((4, 3, 8)) + 0.5))

    def test_rates_and_lists(self) -> None:
        model = nn.Sequential(nn.Linear(8, 4))
        self.refuse(model, Learn(["0"], 1e-9), "change lr")
        self.refuse(model, Learn(["0"], 1e9), "change lr")
        for bad in (lambda: Learn([], 0.1), lambda: Learn(["a", "a"], 0.1), lambda: Learn(list("abcdefghi"), 0.1),
                    lambda: Learn(["a"], 0), lambda: Learn(["a"], float("nan")), lambda: Learn(["a"], 0.1, 0.5)):
            with self.assertRaises(ExportError):
                bad()
        self.assertEqual(Learn("head", 0.1).layers, ("head",))

    def test_without_learn_the_file_has_no_records(self) -> None:
        small = calibrate(prepare(nn.Linear(8, 4)), [self.x]).eval()
        program = compile(small, self.x[:1])
        self.assertEqual((program.learn, program.to_bytes()[30]), ((), 0))


if __name__ == "__main__":
    unittest.main()
