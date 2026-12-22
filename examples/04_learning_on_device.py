"""A calculator that learns your handwriting.

The model is trained on the computer with one font of digits. Then "you" write digits in a different hand.
The calculator gets them one at a time with the right answer and learns on the device, in whole numbers:
both of its layers, with wgl_learn in C. So that it doesn't forget the printed digits, it keeps 100 of them
(3,500 bytes) and goes over one after every two of yours. The Python twin predicts every step byte for byte, so this script
can show what the calculator will learn, and check that the C runtime learns exactly that.

    python examples/04_learning_on_device.py            # about 10 s
    python examples/04_learning_on_device.py --quick    # for the tests
    python examples/04_learning_on_device.py --guard    # wgl_learn_guarded instead of wgl_learn

With --guard the calculator learns in batches of 20 and keeps a batch only if it then gets at least as many
of the 100 kept printed digits right as before (DESIGN.md, section 13).
"""
from __future__ import annotations

import shutil

import numpy as np

import _common as common
import waggle as wg
from waggle import data, interp, nn, optim
from waggle.export import Learn, compile, pack, with_learned
from waggle.quant import calibrate, prepare
from waggle.tensor import Tensor

# "Your handwriting": the same ten digits drawn differently (no slash in the 0, a 1 without a foot, an open 4,
# a 7 with a bar, a flat-topped 3...). The model never sees these while it is trained on the computer.
YOUR_HAND = (
    "01110 10001 10001 10001 10001 10001 01110",
    "00100 01100 10100 00100 00100 00100 00100",
    "01110 10001 00001 00110 01000 10000 11111",
    "11111 00010 00100 00010 00001 10001 01110",
    "10010 10010 10010 11111 00010 00010 00010",
    "11111 10000 10000 11110 00001 00001 11110",
    "01110 10000 10000 11110 10001 10001 01110",
    "11111 00001 00010 01110 00100 01000 01000",
    "01110 10001 01010 00100 01010 10001 01110",
    "01110 10001 10001 01111 00001 00001 01110",
)
RATE = 0.01      # 0.05 learns the hand a little more and forgets 3 to 4 times as much print (LAB.md, W-029)
PASSES = 3
BATCH = 20      # examples of the stream in one guarded call


def handwritten(count: int, seed: int, noise: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Digits in YOUR_HAND, moved by up to one pixel and with noisy pixels, like data.digits."""
    rng = np.random.default_rng(seed)
    glyphs = np.array([[[int(c) for c in row] for row in g.split()] for g in YOUR_HAND], dtype=np.float32)
    labels = rng.permutation(np.arange(count) % 10)
    wide = np.pad(glyphs, ((0, 0), (1, 1), (1, 1)))
    tops, lefts = rng.integers(0, 3, (2, count))
    rows = tops[:, None, None] + np.arange(7)[None, :, None]
    cols = lefts[:, None, None] + np.arange(5)[None, None, :]
    pictures = wide[labels[:, None, None], rows, cols]
    pictures = np.abs(pictures - (rng.random(pictures.shape) < noise)).astype(np.float32)
    return pictures.reshape(count, 35), labels


def with_rehearsal(mine: tuple, kept: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Your digits in order, with one of the kept printed digits after every second one."""
    xs, ys, k = [], [], 0
    for i, (x, y) in enumerate(zip(*mine)):
        xs.append(x)
        ys.append(y)
        if i % 2 == 1:
            xs.append(kept[0][k % len(kept[1])])
            ys.append(kept[1][k % len(kept[1])])
            k += 1
    return np.array(xs), np.array(ys)


def accuracy(program, block: bytes | None, x: np.ndarray, y: np.ndarray) -> float:
    """What the calculator gets right, with the learned weights in `block` (None: the weights in the file)."""
    machine = interp.Interpreter(program)
    if block is not None:
        machine.learn_resume(block)
    return float(np.mean([machine.run(row).argmax() == label for row, label in zip(x, y)]))


def float_baseline(model: nn.Module, stream: tuple, test: tuple, rate: float = RATE) -> float:
    """The same layers, the same examples in the same order, learned with float SGD from the float weights.

    Only roughly what the integers should match: the device starts from the rounded weights.
    """
    copy = nn.Sequential(nn.Linear(35, model[0].weight.shape[0]), nn.ReLU(), nn.Linear(model[0].weight.shape[0], 10))
    copy.load_state_dict(model.state_dict())
    sgd = optim.SGD(copy.parameters(), lr=rate)
    for _ in range(PASSES):
        for x, label in zip(*stream):
            loss = nn.functional.cross_entropy(copy(Tensor(x[None])), Tensor(np.array([label])))
            sgd.zero_grad()
            loss.backward()
            sgd.step()
    with wg.no_grad():
        return float(np.mean(copy(Tensor(test[0])).data.argmax(1) == test[1]))


def learn_on_device(program, stream: tuple) -> tuple[bytes, int | None, int]:
    """Every example once: run, then learn. C (if there is a compiler) must keep the same bytes as the twin.

    Returns the learn memory, how many steps C checked (None without a compiler) and the skipped rows.
    """
    twin = interp.Interpreter(program)
    twin.learn_start()
    c = None
    if shutil.which("cc"):
        from waggle.runtime import host
        c = host.Model(program.to_bytes())
        c.learn_start()
    inp = program.tensors[program.inputs[0]]
    for x, label in [pair for _ in range(PASSES) for pair in zip(*stream)]:
        twin.run(x)
        twin.learn(int(label))
        if c is not None:
            c.run(pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype))
            c.learn(int(label))
            if c.learn_block() != twin.learn_block():
                raise SystemExit("C and Python learned different bytes: a bug in Waggle")
    return twin.learn_block(), (twin.steps if c is not None else None), twin.skipped


def learn_guarded(program, stream: tuple, kept: tuple) -> tuple[bytes, int | None, int, int, int]:
    """Like learn_on_device, in batches that are kept only if the kept printed digits don't get worse.

    Returns the learn memory, how many calls C checked (None without a compiler), the skipped rows,
    and how many of how many batches were refused.
    """
    twin = interp.Interpreter(program)
    twin.learn_start()
    c = None
    if shutil.which("cc"):
        from waggle.runtime import host
        c = host.Model(program.to_bytes())
        c.learn_start()
    inp = program.tensors[program.inputs[0]]

    def record(x: np.ndarray, label: int) -> bytes:
        return pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype) + bytes([int(label)])

    kept_bytes = b"".join(record(x, y) for x, y in zip(*kept))
    calls, refused = 0, 0
    for _ in range(PASSES):
        for start in range(0, len(stream[1]), BATCH):
            x, y = stream[0][start:start + BATCH], stream[1][start:start + BATCH]
            accepted = twin.learn_guarded(x, y, *kept)
            calls, refused = calls + 1, refused + (not accepted)
            if c is not None:
                batch = b"".join(record(a, b) for a, b in zip(x, y))
                if (c.learn_guarded(batch, kept_bytes, len(y), len(kept[1])), c.learn_block()) != (
                        accepted, twin.learn_block()):
                    raise SystemExit("C and Python learned different bytes: a bug in Waggle")
    return twin.learn_block(), (calls if c is not None else None), twin.skipped, refused, calls


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--guard", action="store_true", help="learn in batches kept only if nothing is lost")
    parser.add_argument("--rate", type=float, default=RATE, help=f"learning rate on the device (default {RATE})")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wg.manual_seed(0)
    seen = 40 if args.quick else 200
    train = data.digits(600 if args.quick else 2000)
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)
    model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
    common.fit(model, loader, nn.functional.cross_entropy, 3 if args.quick else 6, 1e-2)
    small = calibrate(prepare(model, weights="int8"), loader).eval()
    program = compile(small, Tensor(train.arrays[0][:1]), learn=Learn(["0", "2"], lr=args.rate))

    mine, mine_test = handwritten(seen, seed=1), handwritten(500, seed=2)
    printed, kept = data.digits(300, seed=3).arrays, data.digits(100, seed=4).arrays
    stream = with_rehearsal(mine, kept)
    before = accuracy(program, None, *mine_test)
    if args.guard:
        block, checked, skipped, refused, calls = learn_guarded(program, stream, kept)
    else:
        block, checked, skipped = learn_on_device(program, stream)
    after = accuracy(program, block, *mine_test)
    in_float = float_baseline(model, stream, mine_test, args.rate)

    print(f"trained on the computer with printed digits; {seen} of your digits seen on the device, {PASSES} times each")
    print(f"your digits, accuracy before learning:   {before:.3f}")
    print(f"your digits, accuracy after learning:    {after:.3f}   (float SGD on the same layers: {in_float:.3f})")
    print(f"printed digits, before -> after:         {accuracy(program, None, *printed):.3f} -> "
          f"{accuracy(program, block, *printed):.3f}")
    print(f"learn memory on the device: {len(block)} bytes; rows skipped to keep the sum bound: {skipped}")
    if args.guard:
        print(f"guard: {refused} of {calls} batches of {BATCH} refused, the {len(kept[1])} kept printed digits "
              "never got worse")
    if checked is not None:
        what = "guarded calls" if args.guard else "learning steps"
        print(f"C runtime: {checked} {what}, the same learn memory as the Python twin after every one")
    out = args.out / "learned.wgl"
    with_learned(program, block).save(out)
    program.save(args.out / "learner.wgl")
    print(f"saved {args.out / 'learner.wgl'} (learns on the device) and {out} (what it learned, frozen)")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
