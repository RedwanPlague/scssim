from __future__ import annotations
from dataclasses import dataclass
from numpy.typing import NDArray
from typing import Any, Literal, Self
from typing_extensions import TypeAlias
from dataclasses import dataclass
import numpy as np

Data: TypeAlias = NDArray[np.uint8]
Rect: TypeAlias = tuple[int, int, int, int]
Axis: TypeAlias = Literal['x', 'y']

@dataclass
class Cut:
    diff: float
    dist: float
    rect: Rect
    axis: Axis
    pos: int

class Tree:
    def __init__(self: Self, data: Data, steps: int, padding: int) -> None: ...
    def get_gain_curve(self: Self, im: Data) -> Any: ...

__name__ = ...
