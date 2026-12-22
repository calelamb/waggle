"""Module: a piece of a model that knows its parameters and its parts."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from waggle.tensor import Tensor


class Parameter(Tensor):
    """A tensor that is trained."""

    def __init__(self, data: Any, dtype: Any = np.float32) -> None:
        super().__init__(data, requires_grad=True, dtype=dtype)


class Module:
    """Base class. Assign Parameters and Modules as attributes and write forward().

    Example::

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(4, 2)

            def forward(self, x):
                return self.layer(x).tanh()
    """

    def __init__(self) -> None:
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self.training = True

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, (Parameter, Module)) and "_modules" not in self.__dict__:
            raise AttributeError("call super().__init__() first")
        for registry, kind in (("_parameters", Parameter), ("_modules", Module)):
            entries = self.__dict__.get(registry)
            if entries is None:
                continue
            if isinstance(value, kind):
                entries[name] = value
            else:
                entries.pop(name, None)
        super().__setattr__(name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no forward()")

    # ---- hooks for fake quantization ----

    def weight_for_use(self) -> Tensor:
        """The weight as forward() should use it. Quantization replaces this per instance."""
        return self.weight

    def observe(self, name: str, tensor: Tensor) -> Tensor:
        """Every result passes through here. Quantization and calibration replace this per instance."""
        return tensor

    # ---- walking ----

    def named_children(self) -> Iterator[tuple[str, Module]]:
        yield from self._modules.items()

    def children(self) -> Iterator[Module]:
        yield from self._modules.values()

    def named_modules(self) -> Iterator[tuple[str, Module]]:
        """This module and everything inside, outer before inner, each once."""
        seen: set[int] = set()
        stack: list[tuple[str, Module]] = [("", self)]
        while stack:
            prefix, module = stack.pop()
            if id(module) in seen:
                continue
            seen.add(id(module))
            yield prefix, module
            inner = [(f"{prefix}.{n}" if prefix else n, m) for n, m in module.named_children()]
            stack.extend(reversed(inner))

    def modules(self) -> Iterator[Module]:
        return (module for _, module in self.named_modules())

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        seen: set[int] = set()
        for prefix, module in self.named_modules():
            for name, parameter in module._parameters.items():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield (f"{prefix}.{name}" if prefix else name), parameter

    def parameters(self) -> Iterator[Parameter]:
        return (parameter for _, parameter in self.named_parameters())

    # ---- state ----

    def train(self, mode: bool = True) -> Module:
        for module in self.modules():
            module.training = mode
        return self

    def eval(self) -> Module:
        return self.train(False)

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.grad = None

    def astype(self, dtype: Any) -> Module:
        """Change the number type of all parameters, for example to np.float64 for gradient checks."""
        for parameter in self.parameters():
            parameter.data = parameter.data.astype(dtype)
            parameter.grad = None
        return self

    def state_dict(self) -> dict[str, np.ndarray]:
        """Copies of all parameters by name."""
        return {name: parameter.numpy() for name, parameter in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Take over the values of a state_dict. Nothing changes if anything does not fit."""
        own = dict(self.named_parameters())
        missing = sorted(set(own) - set(state))
        unexpected = sorted(set(state) - set(own))
        if missing or unexpected:
            raise KeyError(f"state_dict does not fit: missing {missing}, unexpected {unexpected}")
        arrays = {name: np.array(state[name], dtype=own[name].dtype) for name in own}
        for name, array in arrays.items():
            if array.shape != own[name].shape:
                raise ValueError(f"{name}: shape {array.shape} does not fit {own[name].shape}")
        for name, array in arrays.items():
            own[name].data = array


class Sequential(Module):
    """Modules one after the other. Example: ``Sequential(Linear(2, 8), Tanh(), Linear(8, 1))``"""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        for number, layer in enumerate(layers):
            if not isinstance(layer, Module):
                raise TypeError(f"Sequential takes Modules, item {number} is {type(layer).__name__}")
            setattr(self, str(number), layer)

    def forward(self, x: Any) -> Any:
        for layer in self.children():
            x = layer(x)
        return x

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, position: int) -> Module:
        return list(self._modules.values())[position]

    def __iter__(self) -> Iterator[Module]:
        return iter(list(self._modules.values()))
