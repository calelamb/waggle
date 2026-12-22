"""RNN and GRU. They are built from Linear layers, so each weight has the usual hooks."""
from __future__ import annotations

import numpy as np

from waggle import functional as F
from waggle.nn.linear import Linear
from waggle.nn.module import Module, Parameter
from waggle.tensor import Tensor, generator


def _orthogonal(size: int) -> Parameter:
    """A random rotation: a recurrent weight that neither grows nor shrinks the state at the start."""
    q, r = np.linalg.qr(generator().standard_normal((size, size)))
    return Parameter(q * np.sign(np.diag(r)))


class _Recurrent(Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size

    def step(self, x: Tensor, state: Tensor | None = None) -> Tensor:
        """One moment: x [batch, in] and state [batch, hidden] give the new state. None means zeros."""
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(f"{type(self).__name__}.step expects [batch, {self.input_size}], not {x.shape}")
        if state is None:
            state = Tensor(np.zeros((x.shape[0], self.hidden_size)), dtype=x.dtype)
        if state.shape != (x.shape[0], self.hidden_size):
            raise ValueError(f"the state must be [{x.shape[0]}, {self.hidden_size}], not {state.shape}")
        return self.observe("state", self._cell(x, state))

    def _cell(self, x: Tensor, state: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """x [batch, time, in] to (all states [batch, time, hidden], last state [batch, hidden])."""
        if x.ndim != 3 or x.shape[2] != self.input_size or x.shape[1] < 1:
            raise ValueError(f"{type(self).__name__} expects [batch, time, {self.input_size}], not {x.shape}")
        states = []
        for t in range(x.shape[1]):
            state = self.step(x[:, t], state)
            states.append(state)
        return F.stack(states, dim=1), state


class RNN(_Recurrent):
    """h' = tanh(input(x) + hidden(h)). Example: ``outputs, last = RNN(4, 16)(x)``"""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__(input_size, hidden_size)
        self.input = Linear(input_size, hidden_size)
        self.hidden = Linear(hidden_size, hidden_size, bias=False)
        self.hidden.weight = _orthogonal(hidden_size)

    def _cell(self, x: Tensor, state: Tensor) -> Tensor:
        return F.tanh(self.input(x) + self.hidden(state))


class GRU(_Recurrent):
    """A gated recurrent unit.

    With [a, b] meaning joined side by side::

        r, z = sigmoid(gates([x, h]))        (reset and update, split in the middle)
        n    = tanh(candidate([x, r * h]))
        h'   = (1 - z) * h + z * n

    Example: ``outputs, last = GRU(4, 16)(x)``
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__(input_size, hidden_size)
        self.gates = Linear(input_size + hidden_size, 2 * hidden_size)
        self.candidate = Linear(input_size + hidden_size, hidden_size)

    def _cell(self, x: Tensor, state: Tensor) -> Tensor:
        gates = self.observe("gates", F.sigmoid(self.gates(F.concat([x, state], dim=1))))
        reset, update = gates[:, : self.hidden_size], gates[:, self.hidden_size :]
        kept = self.observe("kept", reset * state)
        new = self.observe("new", F.tanh(self.candidate(F.concat([x, kept], dim=1))))
        return (1.0 - update) * state + update * new
