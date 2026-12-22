"""Builds the bare-metal harness and the runtime for the eZ80, and makes the flash image the emulator boots.

Adapted from the Pico lab's kernel/bench.py and firmware/hosttest/rom_stub.py (same authors). The CE C toolchain
and the emulator are not part of this repository: WAGGLE_CEDEV and WAGGLE_CEMU point to them.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "targets" / "ti84ce" / "harness"
RUNTIME = ROOT / "runtime"
ASSEMBLY = RUNTIME / "ez80"
# Which inner loops a build has: the assembly of runtime/ez80, or the portable C of runtime/kernels.c.
KERNELS = ("asm", "c")
FLAGS = ("-Oz", "-DWGL_SUM24", "-D__TICE__=1", "-ffunction-sections", "-fdata-sections", "-fno-addrsig",
         "-Wall", "-Wextra", "-Werror")
FLASH_BYTES = 0x400000
VERSION_AT = 0x20000
# Our own empty header, so that the emulator knows which model to imitate (from the Pico lab; no TI code).
VERSION = bytes.fromhex("800F00000040" "80121300" "802100" "80320000" "80A100" "80C20000") + bytes(46)


class TargetError(RuntimeError):
    """The toolchain, the build or the emulator failed. Never a result of the model."""


def cedev() -> Path | None:
    value = os.environ.get("WAGGLE_CEDEV")
    return Path(value) if value else None


def emulator() -> Path | None:
    value = os.environ.get("WAGGLE_CEMU")
    return Path(value) if value else None


def missing() -> str:
    """Why nothing can run here; empty if everything is there."""
    if cedev() is None or not (cedev() / "bin" / "ez80-clang").is_file():
        return "set WAGGLE_CEDEV to the CE C toolchain folder"
    if emulator() is None or not os.access(emulator(), os.X_OK) or not emulator().is_file():
        return "set WAGGLE_CEMU to the cemu-headless program"
    if not (HARNESS / "main.c").is_file() or not (RUNTIME / "waggle.c").is_file():
        return f"the harness and runtime sources are not under {ROOT} (use a checkout of the repository)"
    return ""


@dataclass(frozen=True)
class Build:
    flash: bytes          # the boot code and the program, without any model
    code_bytes: int       # the runtime's own code and constants
    program_bytes: int    # everything that is copied to RAM: runtime, harness, C library routines
    kernels: str          # "asm" or "c"


def _call(command: list, what: str) -> str:
    try:
        done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise TargetError(f"{what} could not run: {error}") from error
    if done.returncode != 0:
        raise TargetError(f"{what} failed:\n{done.stderr[-4000:]}")
    return done.stdout


def _tool(name: str) -> Path:
    return cedev() / "binutils" / "bin" / f"z80-none-elf-{name}"


@functools.lru_cache(maxsize=1)
def _check_ix():
    spec = importlib.util.spec_from_file_location("waggle_check_ix", HARNESS / "check_ix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources(kernels: str = "asm", harness: str = "main.c") -> list[Path]:
    """The runtime (every .c file, so that new ones are picked up) and the harness.

    With "asm", runtime/ez80/kernels.c stands in for runtime/kernels.c and every .s file beside it is added.
    """
    if kernels not in KERNELS:
        raise ValueError(f"kernels is 'asm' or 'c', not {kernels!r}")
    files = sorted(RUNTIME.glob("*.c"))
    if kernels == "asm":
        files = [f for f in files if f.name != "kernels.c"]
        files += [ASSEMBLY / "kernels.c", *sorted(ASSEMBLY.glob("*.s"))]
    return [*files, HARNESS / harness]


def toolchain_version() -> str:
    return _call([cedev() / "bin" / "cedev-config", "--version"], "cedev-config").strip()


def _key(kernels: str, harness: str) -> str:
    digest = hashlib.sha256()
    files = [*sources(kernels, harness), *sorted(RUNTIME.glob("*.h")), RUNTIME / "kernels.c", HARNESS / "boot.s",
             HARNESS / "link.ld", HARNESS / "check_ix.py", Path(__file__)]
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    digest.update(repr((toolchain_version(), str(cedev()), FLAGS, kernels)).encode())
    return digest.hexdigest()[:16]


def _assemble(source: Path, out: Path) -> Path:
    _call([_tool("as"), "-march=ez80+full", source, "-o", out], f"assembling {source.name}")
    return out


def _compile(source: Path, folder: Path) -> Path:
    if source.suffix == ".s":
        return _assemble(source, folder / f"{source.stem}.asm.o")
    assembly, out = folder / f"{source.stem}.s", folder / f"{source.stem}.o"
    _call([cedev() / "bin" / "ez80-clang", "-S", *FLAGS, "-mllvm", "-z80-gas-style", "-nostdinc",
           "-isystem", cedev() / "include", f"-I{RUNTIME}", source, "-o", assembly], f"compiling {source.name}")
    found = _check_ix().suspects(assembly)
    if found:
        raise TargetError("the compiler produced code that overwrites its frame pointer:\n" + "\n".join(found))
    return _assemble(assembly, out)


def _sections(path: Path) -> list[tuple[str, int, int, int]]:
    """(name, size, load address, place in the file) of every section."""
    text = _call([_tool("objdump"), "-h", "-w", path], "objdump")
    rows = re.findall(r"^\s*\d+\s+(\S+)\s+(\w+)\s+\w+\s+(\w+)\s+(\w+)", text, re.M)
    return [(name, int(size, 16), int(load, 16), int(offset, 16)) for name, size, load, offset in rows]


def _code_bytes(objects: list[Path]) -> int:
    return sum(size for path in objects for name, size, _, _ in _sections(path)
               if name.startswith((".text", ".rodata", ".data")) and not name.endswith("_portable"))


def _link(folder: Path, objects: list[Path]) -> Path:
    boot, out = folder / "boot.o", folder / "harness.elf"
    _call([_tool("as"), "-march=ez80+full", HARNESS / "boot.s", "-o", boot], "assembling boot.s")
    libraries = [cedev() / "lib" / x for x in ("crt/libcrt.a", "libc/libc.a", "softfloat/libsoftfloat.a")]
    _call([_tool("ld"), "--no-warn-rwx-segments", "--no-warn-execstack", "--gc-sections", "-e", "_start",
           "-T", HARNESS / "link.ld", "-o", out, boot, *objects, "--start-group", *libraries, "--end-group"],
          "linking")
    return out


def _image(elf: Path) -> tuple[bytes, int]:
    flash = bytearray(b"\xff" * (VERSION_AT + len(VERSION)))
    body, program = elf.read_bytes(), 0
    for name, size, load, offset in _sections(elf):
        if name in (".boot", ".bootver", ".ram"):
            if load + size > VERSION_AT:
                raise TargetError("the program reaches into the version header")
            flash[load:load + size] = body[offset:offset + size]
            program = size if name == ".ram" else program
    flash[VERSION_AT:VERSION_AT + len(VERSION)] = VERSION
    return bytes(flash), program


def _make(folder: Path, kernels: str, harness: str) -> tuple[bytes, int, int]:
    objects = [_compile(source, folder) for source in sources(kernels, harness)]
    runtime_code = _code_bytes(objects[:-1])
    flash, program = _image(_link(folder, objects))
    return flash, program, runtime_code


@functools.lru_cache(maxsize=8)
def _build(key: str, kernels: str, harness: str) -> Build:
    cache = Path(tempfile.gettempdir()) / f"waggle-ti84ce-{key}"
    image, sizes = cache / "flash.bin", cache / "sizes"
    if not (image.is_file() and sizes.is_file()):
        work = Path(tempfile.mkdtemp(prefix="waggle-ti84ce-build-"))
        flash, program, runtime_code = _make(work, kernels, harness)
        (work / "flash.bin").write_bytes(flash)
        (work / "sizes").write_text(f"{runtime_code} {program}\n")
        try:
            work.rename(cache)
        except OSError:       # somebody else built it in the meantime
            shutil.rmtree(work, ignore_errors=True)
    code, program = (int(n) for n in sizes.read_text().split())
    return Build(image.read_bytes(), code, program, kernels)


def build(kernels: str = "asm", harness: str = "main.c") -> Build:
    """The harness for the sources as they are now, built once and cached by their hash.

    kernels: "asm" (the eZ80 assembly of runtime/ez80) or "c" (the portable C). Both give the same bytes.
    harness: the program in targets/ti84ce/harness that calls the runtime ("kernels_main.c" calls the kernels).
    """
    reason = missing()
    if reason:
        raise TargetError(reason)
    return _build(_key(kernels, harness), kernels, harness)
