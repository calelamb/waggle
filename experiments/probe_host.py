"""W-017: does a probe run on this computer predict this computer?

    python experiments/probe_host.py [--samples 30] [--out DIR] [--runs 1] [--launcher CMD] [--launches N]

--launcher runs every built binary under a command, for example "taskpolicy -c background", which keeps it on
the efficiency cores of Apple silicon (W-020). --launches N times each model N more times and prints the spread.

Makes a probe project, builds it with cc -O2, runs it and reads the log into a device table. Then it trains the models
of examples 01 to 03, times each with a `--time` project on the same port, and compares with `device.report`.
Nothing is written into the repository.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from waggle import device  # noqa: E402
from waggle.export import load  # noqa: E402
from waggle.probe import make, read  # noqa: E402
from waggle.runtime import host  # noqa: E402

MODELS = {"01_digits.py": "digits.wgl", "02_next_letter.py": "next_letter.wgl", "03_sine_gru.py": "sine_gru.wgl"}
SOURCES = ("probe_main.c", "probe_common.c", "probe_programs.c", "port_host.c")
REPEAT = [5]           # set from --repeat
LAUNCHER: list[str] = []     # set from --launcher


def build_and_run(folder: Path) -> str:
    """The command of the project's README."""
    sources = [folder / name for name in SOURCES] + sorted((folder / "runtime").glob("*.c"))
    command = ["cc", *host.FLAGS, "-O2", f"-I{folder}", f"-I{folder / 'runtime'}", "-o", str(folder / "probe"),
               *map(str, sources)]
    built = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if built.returncode != 0:
        raise RuntimeError(f"cc failed:\n{built.stderr[-4000:]}")
    return run_built(folder)


def run_built(folder: Path) -> str:
    done = subprocess.run([*LAUNCHER, str(folder / "probe")], capture_output=True, text=True, timeout=600,
                          check=True)
    (folder / "probe.log").write_text(done.stdout)
    return done.stdout


def spread(out: Path, models: list[Path], launches: int) -> None:
    """Slowest and fastest of `launches` more runs of each model's timing binary, built already."""
    for model in models:
        ticks = sorted(read.parse_time(run_built(out / f"time-{model.stem}")).ticks for _ in range(launches))
        print(f"{model.stem:<16} {launches} launches: fastest {ticks[0]:,}, median {ticks[len(ticks) // 2]:,}, "
              f"slowest {ticks[-1]:,} ticks, slowest/fastest {ticks[-1] / ticks[0]:.2f}")


def measure_table(out: Path, samples: int, run: int) -> tuple[Path, read.Log]:
    make.write_project(out / "probe", samples=samples, repeat=REPEAT[0])
    log = read.parse(build_and_run(out / "probe"))
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    path = out / f"host{run + 1}.toml"      # one name a run: device.load caches by path
    path.write_text(read.table(log, "host", ram=ram, file=0xFFFFFF, title=f"this computer ({platform.machine()})"))
    return path, log


def train_models(out: Path) -> list[Path]:
    for script in MODELS:
        subprocess.run([sys.executable, str(ROOT / "examples" / script), "--out", str(out / "models")], check=True,
                       capture_output=True, timeout=600, env={**os.environ, "PYTHONPATH": str(ROOT)})
    return [out / "models" / name for name in MODELS.values()]


def time_model(out: Path, model: Path) -> read.Timing:
    folder = out / f"time-{model.stem}"
    make.write_timing_project(folder, model, repeat=REPEAT[0])
    timing = read.parse_time(build_and_run(folder))
    if not timing.ok:
        raise RuntimeError(f"{model.name}: the runtime gave other bytes than the twin")
    return timing


def compare(out: Path, table: Path, models: list[Path]) -> None:
    print(f"{'model':<16} {'operations':>10} {'predicted':>10} {'measured':>9} {'error':>7}   (ticks = ns)")
    for model in models:
        report = device.report(load(model), str(table))
        measured = time_model(out, model).ticks
        error = (report.cycles - measured) / measured
        print(f"{model.stem:<16} {len(report.rows):>10} {report.cycles:>10,} {measured:>9,} {error:>+7.0%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--runs", type=int, default=1, help="measure and compare this many times")
    parser.add_argument("--out", type=Path, help="folder to keep the projects in (default: a temporary one)")
    parser.add_argument("--launcher", default="", help="command to run every built binary under")
    parser.add_argument("--repeat", type=int, default=5, help="runs of each program; the fewest ticks count")
    parser.add_argument("--launches", type=int, default=0, help="time each model this many more times")
    args = parser.parse_args()
    LAUNCHER[:] = shlex.split(args.launcher)
    REPEAT[0] = args.repeat
    print(f"repeat {args.repeat}; launcher: {args.launcher or 'none'}; load average {os.getloadavg()[0]:.1f}")
    with tempfile.TemporaryDirectory(prefix="waggle-probe-") as temporary:
        out = args.out or Path(temporary)
        out.mkdir(parents=True, exist_ok=True)
        models = train_models(out)
        for run in range(args.runs):
            table, log = measure_table(out, args.samples, run)
            means = [row["mean_error"] for row in device.load(table)["op"]]
            print(f"\nrun {run + 1}: {sum(s.ok for s in log.samples)} of {len(log.samples)} samples bit-exact, "
                  f"{read.below_one_tick(log)} below one tick, run overhead {log.run_overhead} ticks")
            print(f"fit error on its own samples: median of the operations' means "
                  f"{sorted(means)[len(means) // 2]:.0%}, largest mean {max(means):.0%}")
            compare(out, table, models)
        if args.launches:
            spread(out, models, args.launches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
