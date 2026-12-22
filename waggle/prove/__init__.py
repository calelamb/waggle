"""What does the model do on every input in a set? A proof or a counterexample (DESIGN.md, section 14).

>>> from waggle import prove
>>> box = prove.Box.around(program, x, eps=2)
>>> verdict = prove.prove(program, box, prove.Class(3))
>>> verdict.status                                        # "proved", "false" or "unknown"
>>> prove.check(program, box, prove.Class(3), verdict.certificate)

The answer is about the integer program, the bytes that run on the device.
"""
from .batch import evaluate, state_tensors
from .bounds import Bounds, bounds
from .domains import Box, Points
from .properties import Class, Never, Range, Where
from .search import Counterexample, Verdict, check, prove

__all__ = ["Bounds", "Box", "Class", "Counterexample", "Never", "Points", "Range", "Verdict", "Where", "bounds",
           "check", "evaluate", "prove", "state_tensors"]
