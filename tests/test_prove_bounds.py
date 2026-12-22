"""Bounds are sound (every run in the box stays inside) and exact on a box of one point."""
from __future__ import annotations

import unittest

import numpy as np

from opcases import I8, counter, single, w, x
from randprog import Generator
from waggle import interp
from waggle.export.graph import LIMITS, Kind, Op, Operation, Tensor, assemble, pack, unpack
from waggle.prove import Box, bounds
from waggle.prove.batch import state_tensors


def random_box(gen: Generator, program) -> tuple[Box, list, list]:
    """A box around random inputs, its corners as lists of arrays. Ids stay inside their table."""
    lows, highs = [], []
    for index, value in zip(program.inputs, gen.inputs_for(program)):
        low, high = LIMITS[program.tensors[index].dtype]
        high = high if gen.inputs[index] is None else gen.inputs[index] - 1
        reach = gen.rng.choice([0, 0, 1, 4, 300], size=value.shape)
        lows.append(np.maximum(value - reach, low))
        highs.append(np.minimum(value + reach, high))
    return Box(tuple(lows), tuple(highs)), lows, highs


def traced(program, inputs: list, states: list) -> list[np.ndarray]:
    """The numbers of every operation's output in one run of the interpreter."""
    machine = interp.Interpreter(program)
    for index, values in zip(state_tensors(program), states):
        machine._write(index, pack(values, program.tensors[index].dtype))
    seen: list[np.ndarray] = []

    def see(step: int, data: bytes) -> None:
        t = program.tensors[program.ops[step].output]
        seen.append(unpack(data, t.dtype, t.shape))

    results = machine.run(*inputs, trace=see)
    return seen, list(results) if isinstance(results, tuple) else [results]


class Soundness(unittest.TestCase):
    def check_program(self, seed: int, state: str) -> bool:
        gen = Generator(seed)
        program = gen.program()
        box, lows, highs = random_box(gen, program)
        try:
            found = bounds(program, box, state=state)
        except ValueError as error:
            self.assertEqual(state, "any", error)
            self.assertIn("arena", str(error))
            return False
        variables = state_tensors(program) if state == "any" else []
        for sample in range(6):
            pick = [lows, highs][sample] if sample < 2 else [gen.rng.integers(a, b + 1)
                                                             for a, b in zip(lows, highs)]
            states = [gen.numbers(program.tensors[i].dtype, program.tensors[i].shape) for i in variables]
            seen, results = traced(program, pick, states)
            for (low, high), values in zip(found.outputs, results):
                self.assertTrue(np.all(low <= values) and np.all(values <= high), f"seed {seed}, an output")
            for step, values in enumerate(seen):
                output = program.ops[step].output
                for low, high in (found.steps[step], found.tensor(output)):
                    self.assertTrue(np.all(low <= values) and np.all(values <= high),
                                    f"seed {seed}, step {step}, {program.ops[step].code.name}")
        return True

    def test_random_programs_fresh(self) -> None:
        for seed in range(150):
            with self.subTest(seed=seed):
                self.check_program(seed, "fresh")

    def test_random_programs_any_state(self) -> None:
        checked = sum(self.check_program(seed, "any") for seed in range(120))
        self.assertGreater(checked, 40)

    def test_a_box_of_one_point_is_the_run(self) -> None:
        for seed in range(150):
            with self.subTest(seed=seed):
                gen = Generator(seed)
                program = gen.program()
                point = gen.inputs_for(program)
                found = bounds(program, Box(tuple(point), tuple(point)))
                for step, values in enumerate(traced(program, point, [])[0]):
                    low, high = found.steps[step]
                    self.assertEqual(low.tolist(), values.tolist())
                    self.assertEqual(high.tolist(), values.tolist())


class Rules(unittest.TestCase):
    def test_weights_keep_their_sign(self) -> None:
        case = single("linear", Op.LINEAR, [x(I8, [0, 0]), w(I8, [[2, -3]])], (I8, (1,)), [0], mult=1, shift=1)
        low, high = bounds(case.program, Box(np.array([0, 0]), np.array([10, 10]))).steps[0]
        self.assertEqual((low.tolist(), high.tolist()), ([-15], [10]))

    def test_argmax_ties_go_to_the_first(self) -> None:
        case = single("argmax", Op.ARGMAX, [x(I8, [0, 0, 0])], (3, (1,)), [0])
        low, high = bounds(case.program, Box(np.array([5, 0, 0]), np.array([5, 5, 6]))).steps[0]
        self.assertEqual((low.tolist(), high.tolist()), ([0], [2]))
        low, high = bounds(case.program, Box(np.array([5, 0, 0]), np.array([5, 5, 5]))).steps[0]
        self.assertEqual((low.tolist(), high.tolist()), ([0], [0]))

    def test_the_arena_of_a_fresh_model_is_zero(self) -> None:
        tensors = [Tensor(I8, (2,)), Tensor(I8, (2,)), Tensor(I8, (2,))]
        program = assemble(tensors, [Operation(Op.ADD, (0, 1), 2, mult=2, shift=1, params=(2,))], [0], [2])
        found = bounds(program, Box(-3, 3))
        self.assertEqual(found.steps[0][1].tolist(), [3, 3])
        with self.assertRaisesRegex(ValueError, "arena"):
            bounds(program, Box(-3, 3), state="any")

    def test_any_state_is_every_number(self) -> None:
        program = counter()
        self.assertEqual(program.tensors[1].kind, Kind.STATE)
        low, high = bounds(program, Box(0, 0), state="any").steps[0]
        self.assertEqual((low.tolist(), high.tolist()), ([-127, -127], [127, 127]))

    def test_packed_views_of_the_same_bytes_are_laid_out_apart(self) -> None:
        """T2 [2, 3] keeps one row per byte, with a slot left over; T2 [6] packs four numbers a byte. Same
        bytes, same count, another layout: the range written through one must not be read through the other."""
        from waggle.export.graph import DType, Program
        from waggle.prove import Range, check, prove
        tensors = (Tensor(DType.T2, (2, 3), Kind.ARENA, 0), Tensor(DType.T2, (6,), Kind.ARENA, 0),
                   Tensor(DType.T2, (6,), Kind.ARENA, 2))
        program = Program(tensors, (Operation(Op.COPY, (1,), 2),), inputs=(0,), outputs=(2,), arena_size=4)
        real = interp.run(program, np.full((2, 3), -2))
        low, high = bounds(program, Box(-2, -1)).outputs[0]
        self.assertTrue(np.all(low <= real) and np.all(real <= high), (low, high, real))
        verdict = prove(program, Box(-2, -1), Range(-2, -1))
        self.assertEqual(verdict.status, "false")
        self.assertFalse(check(program, Box(-2, -1), Range(-2, -1), (("B",),)))

    def test_packed_rows_are_all_behind_the_first_index(self) -> None:
        """T2 [3, 2, 3] has rows of 6, T2 [6, 3] rows of 3: 18 numbers in 6 bytes both, and both end in 3."""
        from waggle.export.graph import DType, Program
        tensors = (Tensor(DType.T2, (3, 2, 3), Kind.ARENA, 0), Tensor(DType.T2, (6, 3), Kind.ARENA, 0),
                   Tensor(DType.T2, (6, 3), Kind.ARENA, 6))
        self.assertEqual((tensors[0].nbytes, tensors[1].nbytes), (6, 6))
        program = Program(tensors, (Operation(Op.COPY, (1,), 2),), inputs=(0,), outputs=(2,), arena_size=12)
        real = interp.run(program, np.full((3, 2, 3), -2))
        low, high = bounds(program, Box(-2, -1)).outputs[0]
        self.assertTrue(np.all(low <= real) and np.all(real <= high), (low, high, real))

    def test_bad_boxes_are_refused(self) -> None:
        for box in (Box(1, 0), Box(-200, 0), Box(0, np.zeros(3, int)), Box(0.5, 1)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                bounds(counter(), box)


if __name__ == "__main__":
    unittest.main()
