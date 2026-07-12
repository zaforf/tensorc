import numpy as np
from dataclasses import dataclass
from ops import Ops

class Node: pass

@dataclass(frozen=True, slots=True)
class Input(Node):
    data: np.ndarray

@dataclass(frozen=True, slots=True)
class Literal(Node):
    value: float

@dataclass(frozen=True, slots=True)
class Apply(Node):
    op: Ops
    args: tuple[Node, ...]

@dataclass(frozen=True, slots=True)
class Reduce(Node):
    op: Ops
    arg: Node
    axis: int
