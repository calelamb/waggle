"""Builds the C runtime on this computer and calls it through ctypes."""

from __future__ import annotations

import ctypes
import functools
import subprocess
import tempfile
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent
SOURCES = tuple(sorted(RUNTIME.glob("*.c")))
FLAGS = ("-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic")


def compile_c(sources: list[Path], output: Path, extra: tuple[str, ...] = ()) -> Path:
    """Compiles with the strict flags. Raises RuntimeError with the compiler's words if it fails."""
    command = ["cc", *FLAGS, *extra, f"-I{RUNTIME}", "-o", str(output), *(str(s) for s in sources)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode != 0:
        raise RuntimeError(f"cc failed:\n{done.stderr}")
    return output


@functools.lru_cache(maxsize=1)
def _library() -> tuple[ctypes.CDLL, tempfile.TemporaryDirectory]:
    """Built once per process, into a temporary folder that goes away with it."""
    folder = tempfile.TemporaryDirectory(prefix="waggle-")
    path = compile_c(list(SOURCES), Path(folder.name) / "libwaggle.so", ("-O2", "-shared", "-fPIC"))
    lib = ctypes.CDLL(str(path))
    pointer, u8, u32 = ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint32
    signatures = {
        "wgl_open": (u8, [pointer, pointer, u32]), "wgl_memory": (u32, [pointer]),
        "wgl_start": (None, [pointer, pointer]), "wgl_input": (pointer, [pointer, u8]),
        "wgl_output": (pointer, [pointer, u8]), "wgl_input_size": (u32, [pointer, u8]),
        "wgl_output_size": (u32, [pointer, u8]), "wgl_run": (u8, [pointer]),
        "wgl_step": (ctypes.c_bool, [pointer]), "wgl_error": (u8, [pointer]),
        "wgl_learn_memory": (u32, [pointer]), "wgl_learn_start": (u8, [pointer, pointer]),
        "wgl_learn_resume": (u8, [pointer, pointer]), "wgl_learn": (u8, [pointer, u8]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib, folder


class WaggleError(RuntimeError):
    def __init__(self, reason: int) -> None:
        super().__init__(f"the C runtime refused with reason {reason} (see waggle.h)")
        self.reason = reason


class Model:
    """A .wgl file opened by the C runtime. Inputs and outputs are the stored bytes."""

    def __init__(self, data: bytes) -> None:
        self._lib = _library()[0]
        self._file = (ctypes.c_uint8 * max(1, len(data))).from_buffer_copy(data or b"\0")
        size = ctypes.c_uint32.in_dll(self._lib, "wgl_model_bytes").value
        self._model = ctypes.create_string_buffer(size)
        reason = self._lib.wgl_open(self._model, self._file, len(data))
        if reason:
            raise WaggleError(reason)
        self._memory = (ctypes.c_uint8 * max(1, self._lib.wgl_memory(self._model)))()
        self._learn = None
        self.reset()

    def reset(self) -> None:
        self._lib.wgl_start(self._model, self._memory)

    def set_inputs(self, *inputs: bytes) -> None:
        for i, data in enumerate(inputs):
            expected = self._lib.wgl_input_size(self._model, i)
            if len(data) != expected:
                raise ValueError(f"input {i} takes {expected} bytes, got {len(data)}")
            ctypes.memmove(self._lib.wgl_input(self._model, i), data, expected)

    def output(self, i: int = 0) -> bytes:
        size = self._lib.wgl_output_size(self._model, i)
        return ctypes.string_at(self._lib.wgl_output(self._model, i), size)

    def run(self, *inputs: bytes) -> None:
        """Sets the inputs and runs the whole model. Read the results with `output`."""
        self.set_inputs(*inputs)
        reason = self._lib.wgl_run(self._model)
        if reason:
            raise WaggleError(reason)

    def step(self) -> bool:
        """One operation. False: that was the last one."""
        more = self._lib.wgl_step(self._model)
        reason = 0 if more else self._lib.wgl_error(self._model)
        if reason:
            raise WaggleError(reason)
        return more

    def memory(self, start: int, size: int) -> bytes:
        """Bytes of the memory (arena first, then state), to compare tensors with the interpreter."""
        return ctypes.string_at(ctypes.addressof(self._memory) + start, size)

    # ---- learning on the device ----

    def _attach(self, function: str, block: ctypes.Array) -> None:
        self._learn = None
        reason = getattr(self._lib, function)(self._model, block)
        if reason:
            raise WaggleError(reason)
        self._learn = block

    def _learn_size(self) -> int:
        return self._lib.wgl_learn_memory(self._model)

    def learn_start(self) -> None:
        """The weights of the file go into a learn memory of this model; from now on it learns."""
        self._attach("wgl_learn_start", (ctypes.c_uint8 * max(1, self._learn_size()))())

    def learn_resume(self, block: bytes) -> None:
        """Goes on with a block saved before (`learn_block`). WaggleError 13 if anything is wrong with it."""
        if len(block) != self._learn_size() or not block:
            self._learn = None
            self._lib.wgl_learn_resume(self._model, None)
            raise WaggleError(13)
        self._attach("wgl_learn_resume", (ctypes.c_uint8 * len(block)).from_buffer_copy(block))

    def learn(self, target: int) -> None:
        """One learning step towards class `target`, after a run."""
        if not 0 <= target <= 255:
            raise WaggleError(10)
        reason = self._lib.wgl_learn(self._model, target)
        if reason:
            raise WaggleError(reason)

    def learn_block(self) -> bytes:
        """The bytes of the C learn memory."""
        if self._learn is None:
            raise WaggleError(13)
        return ctypes.string_at(self._learn, self._learn_size())
