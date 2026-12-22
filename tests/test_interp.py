import unittest

import numpy as np

from opcases import I8, U8, all_cases, counter, single, w, x
from waggle import interp
from waggle.export.graph import Op


class HandCases(unittest.TestCase):
    def test_every_case(self) -> None:
        for case in all_cases():
            with self.subTest(case.name):
                self.assertEqual(interp.run(case.program, *case.inputs).tolist(), case.expected)

    def test_every_operation_has_a_case(self) -> None:
        used = {op.code for case in all_cases() for op in case.program.ops}
        self.assertEqual(used, set(Op))


class Calls(unittest.TestCase):
    def test_state_stays_until_reset(self) -> None:
        machine = interp.Interpreter(counter())
        self.assertEqual(machine.run([3, -3]).tolist(), [3, -3])
        self.assertEqual(machine.run([3, -3]).tolist(), [6, -6])
        machine.reset()
        self.assertEqual(machine.run([1, 1]).tolist(), [1, 1])

    def test_fractions_are_divided_by_the_scale(self) -> None:
        values = interp.quantize_input(np.array([0.5, -0.26, 1000.0, -1000.0]), I8, 0.25)
        self.assertEqual(values.tolist(), [2, -1, 127, -127])

    def test_bad_inputs_are_refused(self) -> None:
        program = counter()
        for bad in ([200, 0], [1, 2, 3], np.array([np.nan, 0.0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                interp.run(program, bad)
        with self.assertRaises(ValueError):
            interp.run(program)

    def test_a_token_outside_of_the_table(self) -> None:
        case = single("embed", Op.EMBED, [x(U8, [2]), w(I8, [[1], [2]])], (I8, (1, 1)), [[0]])
        with self.assertRaisesRegex(ValueError, "outside"):
            interp.run(case.program, *case.inputs)

    def test_trace_sees_every_operation(self) -> None:
        seen = []
        interp.run(counter(), [1, -1], trace=lambda step, data: seen.append((step, data)))
        self.assertEqual(seen, [(0, b"\x01\xff"), (1, b"\x01\xff")])


if __name__ == "__main__":
    unittest.main()
