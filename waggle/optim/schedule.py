"""Learning rate schedules. Call step() once after each epoch or training step."""
from __future__ import annotations

import math

from waggle.optim.optimizer import Optimizer


class _Schedule:
    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer, self.base_lr, self.count = optimizer, optimizer.lr, 0

    def step(self) -> None:
        self.count += 1
        self.optimizer.lr = self.lr_at(self.count)

    def lr_at(self, count: int) -> float:
        raise NotImplementedError


class StepLR(_Schedule):
    """Multiply the rate by gamma every step_size calls. Example: ``StepLR(opt, 10, gamma=0.5)``"""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        super().__init__(optimizer)
        if step_size < 1 or gamma < 0:
            raise ValueError("step_size must be at least 1 and gamma 0 or more")
        self.step_size, self.gamma = step_size, gamma

    def lr_at(self, count: int) -> float:
        return self.base_lr * self.gamma ** (count // self.step_size)


class CosineLR(_Schedule):
    """Follow half a cosine from the first rate down to min_lr. Example: ``CosineLR(opt, 100)``"""

    def __init__(self, optimizer: Optimizer, total_steps: int, min_lr: float = 0.0) -> None:
        super().__init__(optimizer)
        if total_steps < 1 or min_lr < 0:
            raise ValueError("total_steps must be at least 1 and min_lr 0 or more")
        self.total_steps, self.min_lr = total_steps, min_lr

    def lr_at(self, count: int) -> float:
        progress = min(count, self.total_steps) / self.total_steps
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
