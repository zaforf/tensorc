import numpy as np
from enum import Enum
from dataclasses import dataclass

class Ops(Enum):
    ADD = ("+", 2)
    SUB = ("-", 2)
    MUL = ("*", 2)
    DIV = ("/", 2)
    RELU = ("relu", 1)

    @property
    def arity(self):
        return self.value[1]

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

def as_node(x):
    if isinstance(x, Tensor):
        return x.node
    elif isinstance(x, (int, float)):
        return Literal(float(x))
    else:
        raise TypeError(f"unsupported operand type: {type(x).__name__}")

from lower import lower

class Tensor:
    def __init__(self, data):
        self.node = Input(np.asarray(data, dtype=np.float32))

    def __repr__(self):
        return f"{self.__class__.__name__}(node={self.node!r})"

    @classmethod
    def _from_node(cls, node):
        instance = cls.__new__(cls)
        instance.node = node
        return instance

    @staticmethod
    def apply(op, *args):
        args = tuple(as_node(x) for x in args)
        if op.arity != len(args):
            raise TypeError(f"{op.name} expected {op.arity} arguments, got {len(args)}")
        return Tensor._from_node(Apply(op, args))

    def __add__(self, other): return Tensor.apply(Ops.ADD, self, other)
    def __radd__(self, other): return Tensor.apply(Ops.ADD, other, self)
    def __sub__(self, other): return Tensor.apply(Ops.SUB, self, other)
    def __rsub__(self, other): return Tensor.apply(Ops.SUB, other, self)
    def __mul__(self, other): return Tensor.apply(Ops.MUL, self, other)
    def __rmul__(self, other): return Tensor.apply(Ops.MUL, other, self)
    def __truediv__(self, other): return Tensor.apply(Ops.DIV, self, other)
    def __rtruediv__(self, other): return Tensor.apply(Ops.DIV, other, self)

    def lower(self):
        return lower(self)

def relu(x):
    return Tensor.apply(Ops.RELU, x)

if __name__ == "__main__":
    a = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    b = Tensor(np.array([4.0, 5.0, 6.0], dtype=np.float32))

    c = relu(2 - a) * b

    print(c)
