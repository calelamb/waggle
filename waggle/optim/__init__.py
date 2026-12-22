"""Optimizers and learning rate schedules.

>>> opt = optim.Adam(model.parameters(), lr=1e-2)
>>> opt.zero_grad(); loss.backward(); opt.step()
"""
from waggle.optim.mezo import Mezo
from waggle.optim.optimizer import Optimizer, clip_grad_norm
from waggle.optim.rules import SGD, Adam, AdamW
from waggle.optim.schedule import CosineLR, StepLR

__all__ = ["SGD", "Adam", "AdamW", "CosineLR", "Mezo", "Optimizer", "StepLR", "clip_grad_norm"]
