"""A quick before-and-after of the eZ80 costs W-023 and W-024 are about: the section 10 proof per weight, the
CRC per byte, and a learning step per weight, on the first STEPS steps of example 04. The bytes are checked
against the twin. For the full numbers use ez80_learning_and_open.py.

    WAGGLE_CEDEV=... WAGGLE_CEMU=... PYTHONPATH=. python experiments/ez80_quick_costs.py
"""
from __future__ import annotations

import sys

from ez80_learning_and_open import EXAMPLE, example_04, filled, open_costs
from waggle import interp
from waggle.export import pack
from waggle.export.graph import DType
from waggle.targets import ti84ce

STEPS = 60
KB = 10


def learning(program) -> tuple[float, int]:
    """Mean cycles of wgl_learn over the first STEPS steps, and how many weights learn."""
    inp = program.tensors[program.inputs[0]]
    twin, examples = interp.Interpreter(program), []
    twin.learn_start()
    stream = [pair for _ in range(EXAMPLE["PASSES"]) for pair in zip(*STREAM)][:STEPS]
    for x, label in stream:
        examples.append((pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype), int(label)))
        twin.run(x)
        twin.learn(int(label))
    result = ti84ce.learn(program.to_bytes(), examples)
    if result.error or any(s.run_error or s.learn_error for s in result.steps) or result.block != twin.learn_block():
        sys.exit("the eZ80 and the Python twin differ")
    weights = sum(program.tensors[program.ops[r.op].inputs[1]].count for r in program.learn)
    return sum(s.learn_cycles for s in result.steps) / len(result.steps), weights


def main() -> None:
    global STREAM
    if ti84ce.missing():
        sys.exit(f"no eZ80: {ti84ce.missing()}")
    build, STREAM = example_04()
    for dtype in (DType.I8, DType.I4, DType.T2):
        program = filled(dtype, KB)
        weights = program.tensors[program.ops[0].inputs[1]].count
        size = len(program.to_bytes())
        (whole, crc, proof), = open_costs([program.to_bytes()])
        print(f"{dtype.name} {KB} KB: proof {proof / weights:7.1f} cycles a weight, CRC {crc / size:7.1f} a byte, "
              f"wgl_open {whole / 48e6:.3f} s")
    for title, layers in (("last layer", ["2"]), ("both layers", ["0", "2"])):
        cycles, weights = learning(build(layers))
        print(f"learning, {title}: {cycles:,.0f} cycles a step ({cycles / 48e3:.1f} ms), "
              f"{cycles / weights:,.0f} a weight; the same bytes as the twin over {STEPS} steps")


if __name__ == "__main__":
    main()
