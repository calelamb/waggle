"""Fake quantization: train and measure in floating point what the whole numbers will do.

>>> small = wg.quant.prepare(model, weights="int4")     # a changed copy
>>> wg.quant.calibrate(small, loader)
>>> wg.quant.freeze(small)
"""
from __future__ import annotations

from waggle.quant.fake import fake_activation, straight_through
from waggle.quant.formats import WEIGHT_LEVELS, quantize_weight
from waggle.quant.observers import FixedObserver, MovingMaxObserver, PercentileObserver
from waggle.quant.prepare import ActivationHook, InputHook, WeightHook, calibrate, freeze, prepare

__all__ = [
    "WEIGHT_LEVELS", "ActivationHook", "FixedObserver", "InputHook", "MovingMaxObserver", "PercentileObserver",
    "WeightHook", "calibrate", "fake_activation", "freeze", "prepare", "quantize_weight", "straight_through",
]
