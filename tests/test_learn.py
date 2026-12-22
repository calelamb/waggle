"""Learning on the device (DESIGN.md, section 11): the C runtime against the Python twin, the order of calls,
and saving and resuming.

A larger run: python tests/test_learn.py --programs 1000 --steps 20 [--size 3] [--seed 7]
"""

import argparse
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learncases import two_layers  # noqa: E402
from randprog import LearnableGenerator  # noqa: E402
from runtime import host  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.checks import FormatError  # noqa: E402
from waggle.export.fileformat import from_bytes  # noqa: E402
from waggle.export.graph import WIDE, DType, Kind, Program, pack  # noqa: E402
from waggle.export.learnblock import block_size, layout, read_rows, with_learned  # noqa: E402

I8 = DType.I8

SETTINGS = {"programs": 300, "steps": 20, "size": 1, "seed": 0}


class Pair:
    """The same program in C and in Python, side by side."""

    def __init__(self, program: Program) -> None:
        self.program = program
        self.model, self.twin = host.Model(program.to_bytes()), interp.Interpreter(program)

    def memory(self) -> tuple[bytes, bytes]:
        p = self.program
        twin = bytes(self.twin._memory[Kind.ARENA]) + bytes(self.twin._memory[Kind.STATE])
        return self.model.memory(0, p.arena_size + p.state_size), twin

    def run(self, test: unittest.TestCase, inputs: list, where: str) -> None:
        p = self.program
        self.model.run(*(pack(np.asarray(v), p.tensors[i].dtype) for i, v in zip(p.inputs, inputs)))
        self.twin.run(*inputs)
        test.assertEqual(*self.memory(), where)

    def learn(self, test: unittest.TestCase, target: int, where: str) -> None:
        self.model.learn(target)
        self.twin.learn(target)
        test.assertEqual(self.model.learn_block(), self.twin.learn_block(), where)


def classes(program: Program) -> int:
    return layout(program)[-1].out


def at_the_clamp(program: Program, block: bytes) -> int:
    return sum(int((np.abs(read_rows(block, layer)[1]) == 32639).sum()) for layer in layout(program))


class Equivalence(unittest.TestCase):
    def one(self, seed: int, stats: dict) -> None:
        generator = LearnableGenerator(seed, SETTINGS["size"])
        program = generator.learnable()
        pair = Pair(program)
        pair.model.learn_start()
        pair.twin.learn_start()
        self.assertEqual(pair.model.learn_block(), pair.twin.learn_block(), f"seed {seed}: start")
        rng = np.random.default_rng(seed)
        for step in range(SETTINGS["steps"]):
            where = f"seed {seed}, step {step}"
            pair.run(self, generator.inputs_for(program), where)
            likely = int(rng.integers(min(classes(program), 256)))    # a target is one byte
            pair.learn(self, likely if rng.random() < 0.8 else int(rng.integers(min(classes(program), 2))), where)
        block = pair.twin.learn_block()
        self.assertEqual(pair.twin.steps, SETTINGS["steps"])
        stats["rows"] += sum(layer.out for layer in layout(program)) * SETTINGS["steps"]
        stats["skipped"] += pair.twin.skipped
        stats["programs with skipped rows"] += pair.twin.skipped > 0
        stats["programs at the clamp of M"] += at_the_clamp(program, block) > 0
        stats[f"programs with {len(program.learn)} layers"] += 1
        stats["programs with wide logits"] += bool(program.ops[program.learn[-1].op].flags & WIDE)

    def test_python_and_c_learn_the_same_bytes(self) -> None:
        keys = ("rows", "skipped", "programs with skipped rows", "programs at the clamp of M",
                "programs with 1 layers", "programs with 2 layers", "programs with 3 layers",
                "programs with wide logits")
        stats = dict.fromkeys(keys, 0)
        for seed in range(SETTINGS["seed"], SETTINGS["seed"] + SETTINGS["programs"]):
            self.one(seed, stats)
        for key in keys:
            self.assertGreater(stats[key], 0, key)
        if SETTINGS["programs"] != 300 or SETTINGS["size"] != 1:
            print(f"\n{SETTINGS['programs']} programs x {SETTINGS['steps']} steps: {stats}")


class Calls(unittest.TestCase):
    X = (np.array([100, -128, 50, 7]),)

    def refuses(self, call, reason: int) -> None:
        with self.assertRaises((host.WaggleError, FormatError)) as caught:
            call()
        self.assertEqual(caught.exception.reason, reason)

    def test_order_of_calls(self) -> None:
        pair = Pair(two_layers())
        x = pack(self.X[0], I8)
        for side, run in ((pair.model, lambda: pair.model.run(x)), (pair.twin, lambda: pair.twin.run(*self.X))):
            self.refuses(lambda: side.learn(0), 13)          # not started
            self.refuses(side.learn_block, 13)
            run()
            side.learn_start()
            self.refuses(lambda: side.learn(0), 13)          # needs a run after the start
            run()
            self.refuses(lambda: side.learn(2), 10)          # two classes
            side.learn(1)
            self.refuses(lambda: side.learn(1), 13)          # the activations are stale
            run()
            side.reset()
            self.refuses(lambda: side.learn(1), 13)
        self.assertEqual(pair.model.learn_block(), pair.twin.learn_block())

    def test_a_run_step_by_step_counts_when_it_is_finished(self) -> None:
        model = host.Model(two_layers().to_bytes())
        model.learn_start()
        model.set_inputs(pack(self.X[0], I8))
        self.assertTrue(model.step())
        self.refuses(lambda: model.learn(0), 13)
        self.assertFalse(model.step())
        model.learn(0)

    def test_a_program_without_learning(self) -> None:
        plain = replace(two_layers(), learn=())
        model, twin = host.Model(plain.to_bytes()), interp.Interpreter(plain)
        self.assertEqual(model._learn_size(), 0)
        for side in (model, twin):
            self.refuses(side.learn_start, 13)
            self.refuses(lambda: side.learn_resume(b""), 13)
        self.refuses(lambda: with_learned(plain, b""), 13)


class Resume(unittest.TestCase):
    def trained(self, seed: int, steps: int = 8) -> tuple[LearnableGenerator, Program, bytes]:
        generator = LearnableGenerator(seed)
        program = generator.learnable()
        twin = interp.Interpreter(program)
        twin.learn_start()
        for step in range(steps):
            twin.run(*generator.inputs_for(program))
            twin.learn(step % classes(program))
        return generator, program, twin.learn_block()

    def test_a_python_block_goes_on_in_c(self) -> None:
        for seed in range(60):
            generator, program, block = self.trained(seed)
            pair = Pair(program)
            pair.model.learn_resume(block)
            pair.twin.learn_resume(block)
            for step in range(8):
                pair.run(self, generator.inputs_for(program), f"seed {seed}")
                pair.learn(self, step % classes(program), f"seed {seed}")
            self.assertEqual(pair.twin.steps, 16)

    def test_damaged_blocks(self) -> None:
        """One damaged byte: both refuse and stay detached, or both accept and go on identically."""
        rng = np.random.default_rng(5)
        accepted = refused = 0
        for seed in range(40):
            generator, program, block = self.trained(seed, 3)
            pair = Pair(program)
            for _ in range(60):
                bad = bytearray(block)
                bad[int(rng.integers(len(bad)))] ^= int(rng.choice([1, 0x40, 0x80, int(rng.integers(1, 256))]))
                results = []
                for side in (pair.model, pair.twin):
                    try:
                        side.learn_resume(bytes(bad))
                        results.append(0)
                    except (host.WaggleError, FormatError) as error:
                        results.append(int(error.reason))
                self.assertEqual(*results, f"seed {seed}")
                if results[0]:
                    self.assertEqual(results[0], 13)
                    refused += 1
                    with self.assertRaises(host.WaggleError):
                        pair.model.learn_block()
                    continue
                accepted += 1
                pair.run(self, generator.inputs_for(program), f"seed {seed}")
                pair.learn(self, 0, f"seed {seed}")
        self.assertGreater(min(accepted, refused), 200)

    def test_each_reason_to_refuse_a_block(self) -> None:
        program = two_layers()
        twin = interp.Interpreter(program)
        twin.learn_start()
        good, first = twin.learn_block(), layout(program)[0]
        model = host.Model(program.to_bytes())

        def changed(at: int, data: bytes) -> bytes:
            return good[:at] + data + good[at + len(data):]

        blocks = {
            "W is not M rounded": changed(first.w_at, bytes([good[first.w_at] ^ 1])),
            "M out of range": changed(first.m_at, b"\x80\x80"),
            "B out of range": changed(first.b_at, b"\x00\x00\x80"),
            "a row past the bound": changed(first.b_at, (4194303).to_bytes(3, "little")),
            "too short": good[:-1],
        }
        for name, block in blocks.items():
            with self.subTest(name):
                for side in (model, twin):
                    with self.assertRaises((host.WaggleError, FormatError)) as caught:
                        side.learn_resume(block)
                    self.assertEqual(caught.exception.reason, 13)
        model.learn_resume(good)
        self.assertEqual(model.learn_block(), good)

    def test_the_learned_program(self) -> None:
        for seed in range(60):
            generator, program, block = self.trained(seed)
            better = with_learned(program, block)
            self.assertEqual(from_bytes(better.to_bytes()), better)
            old, new = interp.Interpreter(program), interp.Interpreter(better)
            model = host.Model(better.to_bytes())
            old.learn_resume(block)
            inputs = generator.inputs_for(program)
            old.run(*inputs)
            new.run(*inputs)
            model.run(*(pack(np.asarray(v), program.tensors[i].dtype) for i, v in zip(program.inputs, inputs)))
            for index in program.outputs:
                self.assertEqual(old.tensor_bytes(index), new.tensor_bytes(index), f"seed {seed}")
            self.assertEqual(model.output(), new.tensor_bytes(program.outputs[0]))
            self.assertEqual(block_size(better), block_size(program))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
