"""The C runtime against the Python interpreter.

A larger run: python tests/test_runtime.py --programs 50000 --size 3 [--seed 7]
"""

import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opcases import all_cases, counter, single, w, x, I8, U8  # noqa: E402
from randprog import Generator  # noqa: E402
from runtime import host  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.graph import DType, Kind, Op, Operation, Program, Tensor, assemble, pack, unpack  # noqa: E402

SETTINGS = {"programs": 2000, "size": 1, "seed": 0}
CALLS = 3    # so that the state carries something over


def pack_inputs(program: Program, inputs: list) -> list[bytes]:
    return [pack(np.asarray(v), program.tensors[i].dtype) for i, v in zip(program.inputs, inputs)]


def c_trace(model: host.Model, program: Program, inputs: list) -> list[bytes]:
    """The bytes of the output of every operation, read from the memory of the C runtime."""
    model.set_inputs(*pack_inputs(program, inputs))
    seen = []
    for op in program.ops:
        more = model.step()
        t = program.tensors[op.output]
        base = program.arena_size if t.kind == Kind.STATE else 0
        seen.append(model.memory(base + t.offset, t.nbytes))
    if program.ops and more:
        raise AssertionError("the runtime wants to run more operations than the program has")
    return seen


class HandCases(unittest.TestCase):
    def test_every_case(self) -> None:
        for case in all_cases():
            with self.subTest(case.name):
                model = host.Model(case.program.to_bytes())
                model.run(*pack_inputs(case.program, list(case.inputs)))
                out = case.program.tensors[case.program.outputs[0]]
                self.assertEqual(unpack(model.output(), out.dtype, out.shape).tolist(), case.expected)

    def test_state_and_reset(self) -> None:
        model = host.Model(counter().to_bytes())
        for expected in (b"\x03\xfd", b"\x06\xfa"):
            model.run(b"\x03\xfd")
            self.assertEqual(model.output(), expected)
        model.reset()
        model.run(b"\x01\x01")
        self.assertEqual(model.output(), b"\x01\x01")

    def test_narrowing_in_place(self) -> None:
        tensors = [Tensor(DType.I16, (3,)), Tensor(DType.I8, (3,))]
        program = assemble(tensors, [Operation(Op.REQUANT, (0,), 1, mult=1, shift=1)], [0], [1], aliases={1: 0})
        values = np.array([200, -100, 9])
        model = host.Model(program.to_bytes())
        model.run(pack(values, DType.I16))
        self.assertEqual(model.output(), pack(np.array([100, -50, 5]), DType.I8))
        self.assertEqual(interp.run(program, values).tolist(), [100, -50, 5])

    def test_a_model_without_operations(self) -> None:
        model = host.Model(assemble([Tensor(DType.I8, (2,))], [], [0], [0]).to_bytes())
        self.assertFalse(model.step())
        model.run(b"\x05\x06")
        self.assertEqual(model.output(), b"\x05\x06")

    def test_errors(self) -> None:
        case = single("embed", Op.EMBED, [x(U8, [2]), w(I8, [[1], [2]])], (I8, (1, 1)), [[0]])
        model = host.Model(case.program.to_bytes())
        for call in (lambda: model.run(b"\x02"), model.step):
            with self.assertRaises(host.WaggleError) as caught:
                call()
            self.assertEqual(caught.exception.reason, 10)
        model.run(b"\x01")
        self.assertEqual(model.output(), b"\x02")
        with self.assertRaises(host.WaggleError):
            host.Model(b"nothing like a model, but long enough for a header")


class RandomPrograms(unittest.TestCase):
    def check(self, seed: int) -> set:
        generator = Generator(seed, SETTINGS["size"])
        program = generator.program()
        python, model = interp.Interpreter(program), host.Model(program.to_bytes())
        for call in range(CALLS):
            inputs = generator.inputs_for(program)
            expected: list[bytes] = []
            python.run(*inputs, trace=lambda step, data: expected.append(data))
            got = c_trace(model, program, inputs)
            for step, (a, b) in enumerate(zip(expected, got)):
                op = program.ops[step]
                self.assertEqual(a, b, f"seed {seed}, call {call}, operation {step}: {op}, "
                                       f"{[program.tensors[i] for i in op.inputs]}")
            self.assertEqual(len(expected), len(got))
        return {(op.code, program.tensors[i].dtype) for op in program.ops for i in op.inputs}

    def test_python_and_c_give_the_same_bytes(self) -> None:
        used: set = set()
        for seed in range(SETTINGS["seed"], SETTINGS["seed"] + SETTINGS["programs"]):
            used |= self.check(seed)
        self.assertEqual({code for code, _ in used}, set(Op))
        self.assertEqual({dtype for _, dtype in used}, set(DType))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
