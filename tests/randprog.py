"""Random programs that use every operation, dtype and the state. Small on purpose; `size` makes them larger."""

from __future__ import annotations

import numpy as np

from waggle.export.checks import ACTIVATION, SUM_LIMIT
from waggle.export.graph import (CAUSAL, LIMITS, RELU, WIDE, DType, Kind, LearnRecord, Op, Operation, Program, Tensor,
                                 assemble)

I8, I16, I24, U8, I4, T2 = DType.I8, DType.I16, DType.I24, DType.U8, DType.I4, DType.T2


class Generator:
    def __init__(self, seed: int, size: int = 1) -> None:
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.tensors: list[Tensor] = []
        self.values: dict[int, np.ndarray] = {}
        self.inputs: dict[int, int] = {}     # tensor number -> largest value + 1
        self.produced: list[int] = []        # tensors that hold something and may be read
        self.ops: list[Operation] = []
        self.aliases: dict[int, int] = {}

    def side(self, most: int) -> int:
        return int(self.rng.integers(1, most * self.size + 1))

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def pick(self, items: list):
        return items[int(self.rng.integers(len(items)))]

    def numbers(self, dtype: DType, shape: tuple, high: int | None = None) -> np.ndarray:
        low, top = LIMITS[dtype]
        if high is not None:
            low, top = 0, high - 1
        elif dtype == I24:
            top = self.pick([50, 50000, top])
            low = -top
        values = self.rng.integers(low, top + 1, size=shape)
        if self.chance(0.15):    # the edges, where clamping and signs go wrong
            values = np.where(self.rng.random(shape) < 0.5, low, top)
        return values

    def add(self, dtype: DType, shape: tuple, kind: Kind = Kind.ARENA) -> int:
        self.tensors.append(Tensor(dtype, shape, kind))
        return len(self.tensors) - 1

    def weight(self, dtype: DType, shape: tuple, values: np.ndarray | None = None) -> int:
        index = self.add(dtype, shape, Kind.WEIGHTS)
        self.values[index] = self.numbers(dtype, shape) if values is None else values
        return index

    def input(self, dtype: DType, shape: tuple, high: int | None = None) -> int:
        index = self.add(dtype, shape)
        self.inputs[index] = high
        self.produced.append(index)
        return index

    def source(self, dtype: DType, shape: tuple) -> int:
        """A tensor to read: an earlier one (maybe through a reshape), or a new input, state or weight."""
        same = [i for i in self.produced if self.tensors[i].dtype == dtype and self.tensors[i].shape == shape]
        if same and self.chance(0.6):
            return self.pick(same)
        count = int(np.prod(shape))
        nbytes = Tensor(dtype, shape).nbytes    # packed rows start on a new byte, so a view keeps the size
        flat = [i for i in self.produced if self.tensors[i].dtype == dtype and self.tensors[i].count == count
                and self.tensors[i].kind == Kind.ARENA and self.tensors[i].nbytes == nbytes]
        if flat and self.chance(0.3):
            view = self.add(dtype, shape)
            self.aliases[view] = self.pick(flat)
            return view
        where = self.rng.random()
        if where < 0.1:
            index = self.add(dtype, shape, Kind.STATE)
            self.produced.append(index)
            return index
        return self.weight(dtype, shape) if where < 0.25 else self.input(dtype, shape)

    def emit(self, code: Op, inputs: list, dtype: DType, shape: tuple, **settings) -> None:
        output = None
        first = self.tensors[inputs[0]]
        in_place = code in (Op.LUT, Op.ADD, Op.MUL, Op.REQUANT, Op.COPY) and first.kind == Kind.ARENA
        narrow = dtype != I16 or first.dtype == I16
        if in_place and narrow and self.chance(0.3):
            output = self.add(dtype, shape)
            self.aliases[output] = inputs[0]
        states = [i for i in self.produced if self.tensors[i] == Tensor(dtype, shape, Kind.STATE)]
        if output is None and states and self.chance(0.5) and not set(states) & set(inputs):
            output = self.pick(states)
        if output is None:
            output = self.add(dtype, shape, Kind.STATE if self.chance(0.12) else Kind.ARENA)
        if code in (Op.LINEAR, Op.CONV2D, Op.DWCONV2D):
            self.fit(*inputs[1:])
        self.ops.append(Operation(code, tuple(inputs), output, **settings))
        self.produced.append(output)

    def fit(self, weights: int, bias: int | None = None) -> None:
        """Makes rows that could pass the bound of DESIGN.md section 10 small enough; some land right on it."""
        w = np.array(self.values[weights]).reshape(self.tensors[weights].shape)
        b = np.zeros(len(w), int) if bias is None else np.array(self.values[bias])
        for o in range(len(w)):
            size = int(np.abs(w[o]).sum())
            if size * ACTIVATION > SUM_LIMIT:
                w[o] = np.sign(w[o]) * (np.abs(w[o]) * (SUM_LIMIT // ACTIVATION) // size)
                size = int(np.abs(w[o]).sum())
            room = SUM_LIMIT - size * ACTIVATION
            if abs(int(b[o])) > room:
                b[o] = np.sign(b[o]) * (room if self.chance(0.5) else int(self.rng.integers(0, room + 1)))
        self.values[weights] = w
        if bias is not None:
            self.values[bias] = b

    def scaled(self) -> tuple[dict, DType]:
        flags = self.pick([0, 0, RELU, WIDE])
        shift = int(self.rng.integers(1, 31 if self.chance(0.1) else 16))
        settings = {"flags": flags, "mult": int(self.rng.integers(1, 256)), "shift": shift}
        return settings, I16 if flags == WIDE else I8

    def bias(self, inputs: list, outputs: int) -> None:
        if self.chance(0.6):
            inputs.append(self.weight(I24, (outputs,)))

    def linear(self) -> None:
        n, out = self.side(11), self.side(5)
        rows = (self.side(4),) if self.chance(0.5) else ()
        settings, dtype = self.scaled()
        inputs = [self.source(I8, rows + (n,)), self.weight(self.pick([I8, I4, T2]), (out, n))]
        self.bias(inputs, out)
        self.emit(Op.LINEAR, inputs, dtype, rows + (out,), **settings)

    def embed(self) -> None:
        d, t = self.side(5), self.side(5)
        rows = 256 if self.chance(0.2) else self.side(12)
        rows = min(rows, 256)
        known = [i for i in self.produced if self.tensors[i].dtype == U8 and len(self.tensors[i].shape) == 1]
        if rows == 256 and known:
            ids = self.pick(known)
            t = self.tensors[ids].shape[0]
        else:
            ids = self.input(U8, (t,), high=rows)
            self.produced.remove(ids)    # its values only fit this table
        table = self.weight(I8, (rows, d))
        if self.chance(0.5):
            self.emit(Op.EMBED, [ids, table], I8, (t, d))
        else:
            settings, dtype = self.scaled()
            self.emit(Op.EMBED_SUM, [ids, table], dtype, (d,), **settings)

    def any_shape(self) -> tuple:
        return tuple(self.side(4) for _ in range(int(self.rng.integers(1, 5))))

    def lut(self) -> None:
        shape = self.any_shape()
        self.emit(Op.LUT, [self.source(I8, shape), self.weight(I8, (256,))], I8, shape)

    def pairwise(self) -> None:
        shape = self.any_shape()
        inputs = [self.source(I8, shape), self.source(I8, shape)]
        settings, dtype = self.scaled()
        if self.chance(0.5):
            self.emit(Op.ADD, inputs, dtype, shape, params=(int(self.rng.integers(0, 256)),), **settings)
        else:
            self.emit(Op.MUL, inputs, dtype, shape, **settings)

    def concat(self) -> None:
        lead = self.any_shape()[:int(self.rng.integers(0, 3))]
        lasts = [self.side(4) for _ in range(int(self.rng.integers(2, 5)))]
        inputs = [self.source(I8, lead + (n,)) for n in lasts]
        self.emit(Op.CONCAT, inputs, I8, lead + (sum(lasts),))

    def conv(self) -> None:
        h, width, c, out = self.side(6), self.side(6), self.side(4), self.side(4)
        stride, pad = int(self.rng.integers(1, 4)), int(self.rng.integers(0, 3))
        kh = int(self.rng.integers(1, min(3 * self.size, h + 2 * pad) + 1))
        kw = int(self.rng.integers(1, min(3 * self.size, width + 2 * pad) + 1))
        depthwise = self.chance(0.5)
        out = c if depthwise else out
        wtype = self.pick([I8, I4, T2])
        inputs = [self.source(I8, (h, width, c)),
                  self.weight(wtype, (c, kh, kw) if depthwise else (out, kh, kw, c))]
        self.bias(inputs, out)
        settings, dtype = self.scaled()
        shape = ((h + 2 * pad - kh) // stride + 1, (width + 2 * pad - kw) // stride + 1, out)
        self.emit(Op.DWCONV2D if depthwise else Op.CONV2D, inputs, dtype, shape, params=(stride, pad), **settings)

    def pool(self) -> None:
        h, width, c = self.side(6), self.side(6), self.side(4)
        size, stride = int(self.rng.integers(1, min(h, width, 3) + 1)), int(self.rng.integers(1, 4))
        inputs = [self.source(I8, (h, width, c))]
        shape = ((h - size) // stride + 1, (width - size) // stride + 1, c)
        if self.chance(0.5):
            self.emit(Op.MAXPOOL2D, inputs, I8, shape, params=(size, stride))
        else:
            settings, dtype = self.scaled()
            self.emit(Op.AVGPOOL2D, inputs, dtype, shape, params=(size, stride), **settings)

    def products(self) -> None:
        m, n, k = self.side(5), self.side(5), self.side(7)
        settings, dtype = self.scaled()
        if self.chance(0.5):
            self.emit(Op.MATMUL, [self.source(I8, (m, k)), self.source(I8, (n, k))], dtype, (m, n), **settings)
        else:
            self.emit(Op.WSUM, [self.source(I8, (m, n)), self.source(I8, (n, k))], dtype, (m, k), **settings)

    def softmax(self) -> None:
        shape = (self.side(5), self.side(7)) if self.chance(0.7) else (self.side(7),)
        curve = np.rint(255 * np.exp(-np.arange(256) / self.pick([1, 8, 40]))).astype(int)
        values = self.pick([curve, curve, self.numbers(U8, (256,)), np.zeros(256, int)])
        inputs = [self.source(I8, shape), self.weight(U8, (256,), values)]
        self.emit(Op.SOFTMAX, inputs, I8, shape, flags=self.pick([0, CAUSAL]))

    def argmax(self) -> None:
        shape = (self.side(4), self.side(7)) if self.chance(0.5) else (self.side(7),)
        source = self.source(self.pick([I8, I16]), shape)
        self.emit(Op.ARGMAX, [source], U8, (shape[0] if len(shape) == 2 else 1,))

    def copy(self) -> None:
        if self.produced and self.chance(0.5):
            source = self.pick(self.produced)
        else:
            source = self.source(self.pick(list(DType)), self.any_shape())
        t = self.tensors[source]
        shape = t.shape if t.dtype in (I4, T2) or self.chance(0.5) else (t.count,)
        self.emit(Op.COPY, [source], t.dtype, shape)

    def requantize(self) -> None:
        shape = self.any_shape()
        settings, dtype = self.scaled()
        self.emit(Op.REQUANT, [self.source(self.pick([I8, I16]), shape)], dtype, shape, **settings)

    def some_operations(self, count: int) -> None:
        kinds = [self.linear, self.embed, self.lut, self.pairwise, self.concat, self.conv, self.pool,
                 self.products, self.softmax, self.argmax, self.copy, self.requantize]
        for _ in range(count):
            self.pick(kinds)()

    def program(self) -> Program:
        self.some_operations(int(self.rng.integers(1, 9)))
        written = sorted({op.output for op in self.ops})
        outputs = [i for i in written if self.chance(0.4)] or written[-1:]
        return assemble(self.tensors, self.ops, list(self.inputs), outputs[:200], self.values, self.aliases)

    def inputs_for(self, program: Program) -> list[np.ndarray]:
        """New random values for every input of the program."""
        return [self.numbers(program.tensors[i].dtype, program.tensors[i].shape, self.inputs[i])
                for i in program.inputs]


class LearnableGenerator(Generator):
    """A frozen random prefix, then 1 to 3 trainable LINEARs with RELU between (DESIGN.md, section 11)."""

    def features(self, n: int) -> int:
        """What the first trainable layer reads: an input, the result of a frozen layer, or anything."""
        how = self.rng.random()
        if how < 0.4:
            return self.input(I8, (n,))
        if how < 0.8:
            m = self.side(9)
            inputs = [self.input(I8, (m,)), self.weight(I8, (n, m))]
            self.emit(Op.LINEAR, inputs, I8, (n,), flags=self.pick([0, RELU]), mult=int(self.rng.integers(1, 256)),
                      shift=int(self.rng.integers(10, 17)))
            return self.ops[-1].output
        return self.source(I8, (n,))

    def near_the_bound(self, weights: int, bias: int) -> None:
        """Biases that leave almost no room, so that learning steps have to skip rows."""
        sizes = np.abs(self.values[weights]).sum(axis=1)
        room = SUM_LIMIT - sizes * ACTIVATION
        spare = self.rng.integers(0, 600, size=len(sizes))
        signs = self.rng.choice([-1, 1], size=len(sizes))
        self.values[bias] = signs * np.maximum(0, room - spare)

    def trainable(self, x: int, out: int, dtype: DType, flags: int) -> int:
        n = self.tensors[x].shape[0]
        values = self.rng.integers(-127, 128, size=(out, n))
        if self.chance(0.2):    # at the ends, where the master weights are clamped
            values = np.where(self.rng.random((out, n)) < 0.5, -127, 127)
        values = values // self.pick([1, 1, 4, 127])
        values = np.clip(values, -127, 127)
        w = self.weight(I8, (out, n), values)
        b = self.weight(I24, (out,), self.rng.integers(-2000, 2001, size=out))
        output = self.add(dtype, (out,))
        self.fit(w, b)
        if self.chance(0.25):
            self.near_the_bound(w, b)
        shift = int(self.rng.integers(6, 17))
        self.ops.append(Operation(Op.LINEAR, (x, w, b), output, flags, shift, int(self.rng.integers(1, 256))))
        self.produced.append(output)
        return output

    def steps_of(self, first: bool) -> dict:
        def step() -> tuple[int, int]:
            if self.chance(0.25):    # large rates
                return 255, int(self.rng.integers(1, 4))
            return int(self.rng.integers(1, 256)), int(self.rng.integers(5, 16))

        (w_mult, w_shift), (b_mult, b_shift) = step(), step()
        found = {"w_mult": w_mult, "w_shift": w_shift, "b_mult": b_mult, "b_shift": b_shift}
        if not first:
            found["back_mult"] = int(self.rng.integers(1, 256))
            found["back_shift"] = int(self.rng.integers(1, 23) if self.chance(0.2) else self.rng.integers(8, 18))
        return found

    def exp_table(self) -> int:
        curve = np.rint(255 * np.exp(-np.arange(256) / self.pick([1, 8, 40, 200]))).astype(int)
        if self.chance(0.15):
            curve = self.numbers(U8, (256,))
        curve[0] = max(1, curve[0])
        return self.weight(U8, (256,), curve)

    def learnable(self) -> Program:
        self.some_operations(int(self.rng.integers(0, 4)))
        layers = int(self.rng.integers(1, 4))
        x = self.features(self.side(9))
        places, records = [], []
        for k in range(layers):
            last = k == layers - 1
            out = self.side(6)
            if last and layers == 1 and self.chance(0.03):
                out = int(self.rng.integers(250, 300))
            wide = last and self.chance(0.3)
            flags = WIDE if wide else 0 if last else self.pick([0, RELU, RELU])
            x = self.trainable(x, out, I16 if wide else I8, flags)
            places.append(len(self.ops) - 1)
        table = self.exp_table()
        for k, place in enumerate(places):
            records.append(LearnRecord(place, table if k == layers - 1 else 0xFFFF, **self.steps_of(k == 0)))
        outputs = [x]
        if self.tensors[x].shape[0] <= 256 and self.chance(0.5):
            self.emit(Op.ARGMAX, [x], U8, (1,))
            outputs = [self.ops[-1].output] + ([x] if self.chance(0.5) else [])
        return assemble(self.tensors, self.ops, list(self.inputs), outputs, self.values, self.aliases, records)
