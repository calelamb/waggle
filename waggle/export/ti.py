"""Files for the TI-84 Plus CE: a model or a dataset as an AppVar (.8xv), ready to send with TI Connect CE.

    from waggle.export.ti import save_8xv, pack_dataset, to_8xv
    save_8xv(program, "WGLMODEL.8xv", "WGLMODEL")
    Path("WGLDATA.8xv").write_bytes(to_8xv(pack_dataset(inputs, labels), "WGLDATA"))

The file layout is TI's link-file format; this writer follows the Pico lab's tools/cable.py (same authors).
"""

from __future__ import annotations

import re
import struct
from collections.abc import Sequence
from pathlib import Path

SIGNATURE = b"**TI83F*\x1a\x0a\x00"
COMMENT = b"Waggle"
APPVAR = 0x15
ARCHIVED = 0x80
MOST = 65_505                  # bytes of data in one AppVar (DESIGN.md, section 12)
NAME = re.compile(r"[A-Z][A-Z0-9]{0,7}")
DATASET_MAGIC = b"WGD1"
DATASET_HEADER = struct.Struct("<4sHH")


def to_8xv(data: bytes, name: str, archived: bool = True) -> bytes:
    """The bytes of a .8xv file holding `data` as the AppVar `name`."""
    if not NAME.fullmatch(name):
        raise ValueError(f"'{name}' is not an AppVar name: 1 to 8 capital letters or digits, a letter first")
    if len(data) > MOST:
        raise ValueError(f"{len(data):,} bytes of data: an AppVar holds at most {MOST:,}. "
                         "Make the model or dataset smaller.")
    value = struct.pack("<H", len(data)) + bytes(data)
    entry = struct.pack("<HHB8sBBH", 13, len(value), APPVAR, name.encode("ascii"), 0,
                        ARCHIVED if archived else 0, len(value)) + value
    header = SIGNATURE + COMMENT.ljust(42, b"\0") + struct.pack("<H", len(entry))
    return header + entry + struct.pack("<H", sum(entry) & 0xFFFF)


ENTRY = struct.Struct("<HHB8sBBH")   # what to_8xv writes before the data of the one variable
FILE_HEADER = len(SIGNATURE) + 42 + 2


def from_8xv(data: bytes) -> tuple[str, bytes]:
    """(name, payload) of a .8xv file with one AppVar, the reverse of to_8xv. ValueError for anything else."""
    data = bytes(data)
    if not data.startswith(SIGNATURE) or len(data) < FILE_HEADER + ENTRY.size + 4:
        raise ValueError("not an .8xv file")
    length = int.from_bytes(data[FILE_HEADER - 2:FILE_HEADER], "little")
    entry, check = data[FILE_HEADER:-2], int.from_bytes(data[-2:], "little")
    if length != len(entry):
        raise ValueError("the .8xv file is not the length its header says")
    if sum(entry) & 0xFFFF != check:
        raise ValueError("the .8xv file is damaged (checksum)")
    head, size, kind, name, _, _, again = ENTRY.unpack_from(entry)
    value = entry[ENTRY.size:]
    if head != 13 or kind != APPVAR:
        raise ValueError("the .8xv file does not hold an AppVar")
    if not size == again == len(value) or int.from_bytes(value[:2], "little") != len(value) - 2:
        raise ValueError("the sizes in the .8xv file don't agree")
    return name.rstrip(b"\0").decode("latin-1"), value[2:]


def save_8xv(program: object, path: str | Path, name: str) -> None:
    """Writes a Program (or the bytes of a .wgl file) as the AppVar `name`."""
    data = program if isinstance(program, (bytes, bytearray)) else program.to_bytes()
    Path(path).write_bytes(to_8xv(bytes(data), name))


def _stored(value: object) -> bytes:
    """One input as the bytes the runtime reads: bytes as they are, whole numbers one byte each."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    numbers = value.ravel().tolist() if hasattr(value, "ravel") else list(value)
    if any(n != int(n) or not -128 <= n <= 255 for n in numbers):
        raise ValueError("dataset inputs are stored numbers: whole, -128 to 255 (quantize them first)")
    return bytes(int(n) & 255 for n in numbers)


def pack_dataset(inputs: Sequence, labels: Sequence[int]) -> bytes:
    """The records the calculator program targets/ti84ce/demo reads.

    Layout, low byte first: 'WGD1', u16 count, u16 bytes of one input, then for each record the input bytes and one
    label byte. `inputs` are bytes (for example `waggle.export.pack(x, DType.I8)`) or arrays of stored numbers.
    """
    if len(inputs) != len(labels) or not inputs:
        raise ValueError(f"need as many labels as inputs, and at least one; got {len(inputs)} and {len(labels)}")
    records = [_stored(x) for x in inputs]
    size = len(records[0])
    if any(len(r) != size for r in records) or not 1 <= size <= 0xFFFF:
        raise ValueError("every input of a dataset has to have the same number of bytes")
    if any(not 0 <= int(n) <= 255 or int(n) != n for n in labels):
        raise ValueError("labels have to be whole numbers from 0 to 255")
    total = DATASET_HEADER.size + len(records) * (size + 1)
    if total > MOST or len(records) > 0xFFFF:
        raise ValueError(f"the dataset needs {total:,} bytes: an AppVar holds at most {MOST:,}; use fewer records")
    body = b"".join(r + bytes([int(n)]) for r, n in zip(records, labels))
    return DATASET_HEADER.pack(DATASET_MAGIC, len(records), size) + body
