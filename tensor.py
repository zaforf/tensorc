import numpy as np
from node import Input, Literal, Apply, Reduce
from ops import Ops
from lower import lower
from codegen_c import emit_kernel
from runtime import run_c_kernel

def as_node(x):
    if isinstance(x, Tensor):
        return x.node
    elif isinstance(x, (int, float)):
        return Literal(float(x))
    else:
        raise TypeError(f"unsupported operand type: {type(x).__name__}")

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

    def sum(self, axis: int):
        return Tensor._from_node(Reduce(Ops.SUM, self.node, axis))

    def numpy(self):
        expr, inputs, shape = lower(self)
        src = emit_kernel(expr, inputs)
        return run_c_kernel(src, inputs, shape)

def relu(x):
    return Tensor.apply(Ops.RELU, x)

if __name__ == "__main__":
    # (3, 2)
    a = Tensor(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32))
    # (2, )
    b = a.sum(axis=1) + 2
    print(b.numpy())
