"""The learn records of a program (DESIGN.md, section 11). runtime/learn_check.c does the same."""
from __future__ import annotations

from .checks import FormatError, Reason
from .graph import RELU, DType, Kind, LearnRecord, Op, Operation, Program, Tensor

MAX_LEARN = 8
NONE = 0xFFFF


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise FormatError(Reason.LEARN, message)


def _check_steps(r: LearnRecord, k: int) -> None:
    _need(1 <= r.w_mult <= 255 and 1 <= r.b_mult <= 255 and 1 <= r.w_shift <= 15 and 1 <= r.b_shift <= 15,
          f"learn record {k}: a step is out of range")
    if k == 0:
        _need(r.back_mult == 0 and r.back_shift == 0, "the first record hands no gradient back")
    else:
        _need(1 <= r.back_mult <= 255 and 1 <= r.back_shift <= 22, f"learn record {k}: back_mult or back_shift")


def _check_trainable(program: Program, op: Operation, k: int) -> None:
    _need(op.code == Op.LINEAR and len(op.inputs) == 3, f"learn record {k}: needs a LINEAR with a bias")
    x, w = program.tensors[op.inputs[0]], program.tensors[op.inputs[1]]
    _need(len(x.shape) == 1 and w.dtype == DType.I8, f"learn record {k}: needs a 1-D input and int8 weights")
    values = program.weights[w.offset:w.offset + w.nbytes]
    _need(0x80 not in values, f"learn record {k}: a trainable weight may not be -128")


def _check_table(program: Program, index: int) -> None:
    _need(index < len(program.tensors), "the exp table is not a tensor")
    t = program.tensors[index]
    _need(t.dtype == DType.U8 and t.kind == Kind.WEIGHTS and t.shape == (256,) and program.weights[t.offset] > 0,
          "the last record needs a U8 table of 256 in the weights whose first number is not 0")


def _is_logits(program: Program, tensor: int, after: int) -> bool:
    """The last trainable output is an output of the model, or what an ARGMAX reads."""
    return tensor in program.outputs or any(op.code == Op.ARGMAX and op.inputs[0] == tensor
                                            for op in program.ops[after + 1:])


def _share(a: Tensor, b: Tensor) -> bool:
    return a.kind == b.kind and a.offset < b.offset + b.nbytes and b.offset < a.offset + a.nbytes


def _check_kept(program: Program, after: int, op: Operation) -> None:
    """Learning reads the input and the output after the run, so no later operation may write there."""
    kept = [program.tensors[op.inputs[0]], program.tensors[op.output]]
    for later in program.ops[after + 1:]:
        written = program.tensors[later.output]
        _need(not any(_share(written, t) for t in kept),
              f"{later.code.name} writes over what learning still has to read")


def check_learn(program: Program) -> None:
    """Raises FormatError(LEARN). The operations have passed their own checks."""
    records = program.learn
    _need(len(records) <= MAX_LEARN, f"at most {MAX_LEARN} layers learn")
    previous: Operation | None = None
    for k, r in enumerate(records):
        _need(r.reserved == 0 and 0 <= r.op < len(program.ops) and (k == 0 or r.op > records[k - 1].op),
              f"learn record {k}: the records name operations in increasing order")
        _check_steps(r, k)
        op = program.ops[r.op]
        _check_trainable(program, op, k)
        if previous is not None:
            _need(op.inputs[0] == previous.output, f"learn record {k}: does not read the record before")
            _need(program.tensors[op.inputs[1]].shape[0] <= 256,
                  f"learn record {k}: hands a gradient back, so it has at most 256 outputs")
        if k + 1 == len(records):
            _check_table(program, r.table)
            _need(not op.flags & RELU and _is_logits(program, op.output, r.op),
                  "the last record has to make the logits: an output or what ARGMAX reads, without RELU")
        else:
            _need(r.table == NONE, f"learn record {k}: only the last one has a table")
        _check_kept(program, r.op, op)
        previous = op
