"""A thermostat that is proved never to heat a warm room, at every one of its inputs.

    python examples/05_prove_a_thermostat.py [--quick]

Two int8 inputs, in stored steps:
  e  temperature minus setpoint, one step is 0.1 degrees, so -12.7 to 12.7 degrees
  r  how fast the temperature changes, one step is 0.01 degrees a minute
The model answers COOL, IDLE or HEAT. It learns a rule from examples, few of them from a room that is far
too warm. The proof says whether it can ever answer HEAT when e is 20 or more (2 degrees too warm). If it
can, the inputs that break it go back into training, labelled by the rule.
"""
from __future__ import annotations

import time

import numpy as np

import _common as common
import waggle as wg
from waggle import data, nn, prove
from waggle.export.compile import compile as compile_model
from waggle.export.graph import Program
from waggle.quant import calibrate, prepare

COOL, IDLE, HEAT = 0, 1, 2
NAMES = ("COOL", "IDLE", "HEAT")
STEPS = 127          # stored number = float input * STEPS
WARM = 20            # stored steps of e from which HEAT is forbidden
WARM_BOX = prove.Box(np.array([WARM, -127]), np.array([127, 127]))
AHEAD = 30           # the rule looks ahead by r, but never by more than this
ROUNDS = 5
COPIES = 40          # how often a counterexample is put into the training set


def rule(points: np.ndarray) -> np.ndarray:
    """What the thermostat should do with [N, 2] stored (e, r). It looks 10 minutes ahead (e + r), at most
    3 degrees. So from e = 20 on, the rule never says HEAT."""
    ahead = points[:, 0] + np.clip(points[:, 1], -AHEAD, AHEAD)
    return np.where(ahead > 10, COOL, np.where(ahead < -10, HEAT, IDLE))


def samples(count: int, seed: int) -> np.ndarray:
    """Mostly rooms near the setpoint or cold. Only 1 in 100 is far too warm."""
    rng = np.random.default_rng(seed)
    e = rng.integers(-127, 31, count)
    rare = rng.random(count) < 0.01
    e[rare] = rng.integers(31, 128, int(rare.sum()))
    points = np.stack([e, rng.integers(-127, 128, count)], axis=1)
    points[:2] = [[127, 127], [-127, -127]]    # so that calibration finds the scale 1 / 127
    return points


def train(points: np.ndarray, epochs: int) -> Program:
    """Float training, then int8 with a short fine-tune, then the integer program."""
    wg.manual_seed(0)
    x, y = (points / STEPS).astype(np.float32), rule(points)
    loader = data.DataLoader(data.TensorDataset(x, y), 64, shuffle=True, seed=0)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    common.fit(model, loader, nn.functional.cross_entropy, epochs, lr=1e-2)
    small = prepare(model, weights="int8")
    common.fit(small, loader, nn.functional.cross_entropy, 2, lr=2e-3)
    calibrate(small, loader).eval()
    return compile_model(small, example=x[:1], argmax=True)


def show(program: Program, verdict: prove.Verdict, round_number: int) -> None:
    total = (127 - WARM + 1) * 255
    print(f"round {round_number}: never HEAT when e >= {WARM}: {verdict.status}; {verdict.points:,} of "
          f"{total:,} inputs run ({verdict.points / total:.1%}), {verdict.nodes} nodes, {verdict.seconds:.3f} s")
    if verdict.status == "false":
        e, r = verdict.counterexample.inputs[0]
        print(f"  counterexample: e = {e} ({e / 10:+.1f} degrees), r = {r}: the model says "
              f"{NAMES[verdict.counterexample.answer]}, the rule says {NAMES[rule(np.array([[e, r]]))[0]]}")


def repair(count: int, epochs: int) -> tuple[Program, prove.Verdict]:
    """Train, prove, add what broke the proof, again. At most ROUNDS rounds of additions."""
    points = samples(count, seed=0)
    for round_number in range(ROUNDS + 1):
        program = train(points, epochs)
        verdict = prove.prove(program, WARM_BOX, prove.Never(HEAT))
        show(program, verdict, round_number)
        if verdict.status != "false" or round_number == ROUNDS:
            break
        broken = verdict.counterexample.inputs[0].astype(np.int64)[None]
        print(f"  adding it to the training set, labelled by the rule: {broken.tolist()}")
        points = np.concatenate([points, np.repeat(broken, COPIES, axis=0)])
    return program, verdict


def every_input(program: Program) -> None:
    """A property that bounds can't decide, so all 256 * 256 inputs are run."""
    anything = prove.Where(lambda answers: answers[:, 0] <= HEAT)
    started = time.perf_counter()
    verdict = prove.prove(program, prove.Box.all(program), anything)
    seconds = time.perf_counter() - started
    print(f"all inputs (Box.all, every one run): {verdict.status}; {verdict.points:,} inputs run, "
          f"{verdict.nodes} nodes, {seconds:.3f} s")


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    count, epochs = (3000, 6) if args.quick else (6000, 20)
    program, verdict = repair(count, epochs)

    if verdict.status == "proved":
        fine = prove.prove(program, WARM_BOX, prove.Never(HEAT), enumerate_below=64)
        print(f"  with enumerate_below=64: {fine.status}, {fine.points:,} inputs run, {fine.nodes} nodes, "
              f"{fine.seconds:.3f} s")
        checked = prove.check(program, WARM_BOX, prove.Never(HEAT), verdict.certificate)
        print(f"certificate: {len(verdict.certificate)} entries, replayed without the search: "
              f"{'accepted' if checked else 'REJECTED'}")
    else:
        print(f"NOT proved after {ROUNDS} rounds: this model can still heat a warm room")

    every_input(program)
    test = samples(2000, seed=1)
    accuracy = float((prove.evaluate(program, test)[:, 0] == rule(test)).mean())
    print(f"agreement with the rule on 2,000 new inputs: {accuracy:.3f}")
    scale = program.tensors[program.inputs[0]].scale
    print(f"input scale {scale * STEPS:.4f} / {STEPS}, so the stored number is the step")
    common.report_agreement(common.compare_with_c(program, ([row / STEPS] for row in test[:200].astype(float))))
    common.save(program, args.out, "thermostat.wgl")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
