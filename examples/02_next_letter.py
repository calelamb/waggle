"""Guess the next letter: a tiny self-attention model that learns one short text by heart.

    python examples/02_next_letter.py [--quick]

The model sees 8 characters. It is trained and measured on the same text, so the numbers show how
well it fits and how little rounding costs. They do not show that it can write new text.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

import _common as common
import waggle as wg
from waggle import data, interp, nn
from waggle.export.compile import compile as compile_model
from waggle.quant import calibrate, prepare

TEXT = ("the bee dances to show the way to the flowers. the other bees watch the dance and then they fly. "
        "a small machine can learn a small trick, and a small trick is enough to be useful. ")
CONTEXT = 8


def write(machine: interp.Interpreter, windows: data.TextWindows, start: str, length: int) -> str:
    """The most likely next letter, again and again, computed in whole numbers."""
    text = start
    for _ in range(length):
        ids = windows.encode(text[-CONTEXT:])
        text += windows.decode([int(machine.run(ids)[0])])
    return text


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    epochs, fine = (10, 3) if args.quick else (30, 8)

    wg.manual_seed(0)
    windows = data.text_windows(TEXT, CONTEXT)
    x, y = windows.arrays
    size = len(windows.vocab)
    loader = data.DataLoader(windows, 32, shuffle=True, seed=0)

    model = nn.Sequential(nn.Embedding(size, 16), nn.SelfAttention(16, causal=True), nn.Flatten(),
                          nn.Linear(16 * CONTEXT, size))
    common.fit(model, loader, nn.functional.cross_entropy, epochs, lr=1e-2)
    with wg.no_grad():
        in_float = float((model(wg.Tensor(x)).data.argmax(1) == y).mean())

    small = prepare(model, weights="int8")
    common.fit(small, loader, nn.functional.cross_entropy, fine, lr=1e-2)
    calibrate(small, loader).eval()
    program = compile_model(small, example=x[:1], argmax=True)

    machine = interp.Interpreter(program)
    in_whole = float((np.array([machine.run(row)[0] for row in x]) == y).mean())
    same = common.compare_with_c(program, ([row] for row in x))
    commonest = Counter(TEXT).most_common(1)[0][1] / len(TEXT)

    print(f"{len(x)} windows of {CONTEXT} characters, {size} different characters")
    print(f"next letter right, float:          {in_float:.3f}")
    print(f"next letter right, whole numbers:  {in_whole:.3f}  (always the commonest: about {commonest:.3f})")
    print(f"written from 'the bee ': {write(machine, windows, 'the bee ', 60)!r}")
    common.report_agreement(same)
    common.save(program, args.out, "next_letter.wgl")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
