"""The batched evaluator gives the interpreter's numbers, row by row."""
from __future__ import annotations

import unittest

import numpy as np

from opcases import I8, all_cases, counter, single, w, x
from randprog import Generator
from waggle import interp
from waggle.export.graph import Kind, Op, pack
from waggle.prove.batch import evaluate, state_tensors


def rows(results: object) -> list[np.ndarray]:
    return list(results) if isinstance(results, tuple) else [results]


class AgainstTheInterpreter(unittest.TestCase):
    def compare(self, program, batch: list, state: list | None = None) -> None:
        found = rows(evaluate(program, batch, state=state))
        for n in range(len(batch[0])):
            machine = interp.Interpreter(program)
            for index, values in zip(state_tensors(program), state or []):
                machine._write(index, pack(values[n], program.tensors[index].dtype))
            expected = rows(machine.run(*[column[n] for column in batch]))
            for got, want in zip(found, expected):
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(got[n].tolist(), want.tolist())

    def test_every_hand_case(self) -> None:
        for case in all_cases():
            with self.subTest(case.name):
                batch = [np.stack([a, a]) for a in case.inputs]
                for got in rows(evaluate(case.program, batch)):
                    self.assertEqual(got.tolist(), [case.expected, case.expected])

    def test_random_programs(self) -> None:
        for seed in range(250):
            with self.subTest(seed=seed):
                gen = Generator(seed, size=1 + seed % 2)
                program = gen.program()
                drawn = [gen.inputs_for(program) for _ in range(4)]
                batch = [np.stack(column) for column in zip(*drawn)]
                if not batch:
                    continue
                states = [np.stack([gen.numbers(program.tensors[i].dtype, program.tensors[i].shape)
                                    for _ in drawn]) for i in state_tensors(program)]
                self.compare(program, batch, states if seed % 2 else None)

    def test_the_state_can_be_given(self) -> None:
        found = evaluate(counter(), [np.array([[1, 2], [1, 2]])], state=[np.array([[5, 5], [-5, -5]])])
        self.assertEqual(found.tolist(), [[6, 7], [-4, -3]])

    def test_one_input_may_be_a_bare_array(self) -> None:
        self.assertEqual(evaluate(counter(), np.array([[1, 2]])).tolist(), [[1, 2]])

    def test_the_caller_keeps_its_arrays(self) -> None:
        batch = np.array([[1, 2]])
        evaluate(counter(), [batch])
        self.assertEqual(batch.tolist(), [[1, 2]])

    def test_bad_batches_are_refused(self) -> None:
        for bad in ([], [np.zeros((2, 3), int)], [np.full((1, 2), 200)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(counter(), bad)

    def test_a_token_outside_of_the_table(self) -> None:
        case = single("embed", Op.EMBED, [x(3, [1]), w(I8, [[1], [2]])], (I8, (1, 1)), [[0]])
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluate(case.program, [np.array([[2]])])
        self.assertEqual(case.program.tensors[1].kind, Kind.WEIGHTS)


if __name__ == "__main__":
    unittest.main()
