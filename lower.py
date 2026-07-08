import numpy as np
from dataclasses import dataclass, field
from node import Input, Literal, Apply
from ir import IRLoad, IRLiteral, IRApply

@dataclass
class IRContext:
    input_names: dict[int, str] = field(default_factory=dict)
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    counter: int = 0

    def name_for_input(self, node):
        if id(node) not in self.input_names:
            name = "x" + str(self.counter)
            self.input_names[id(node)] = name
            self.inputs[name] = node.data
            self.counter += 1
        return self.input_names[id(node)]

def lower(tensor):
    node = tensor.node
    n = infer_1d_length(node)
    if n is None:
        raise ValueError("cannot compile scalar-only expression without output length")
    ctx = IRContext()
    expr = lower_node(node, ctx)
    return expr, ctx.inputs, n

def lower_node(node, ctx):
    if isinstance(node, Input):
        name = ctx.name_for_input(node)
        return IRLoad(name)

    elif isinstance(node, Literal):
        value = node.value
        return IRLiteral(value)

    elif isinstance(node, Apply):
        return IRApply(node.op, tuple(lower_node(arg, ctx) for arg in node.args))

    raise TypeError(f"unsupported node type: {type(node).__name__}")

def infer_1d_length(node) -> int | None:
    if isinstance(node, Input):
        if node.data.ndim != 1:
            raise ValueError("only 1D tensors supported")
        return node.data.shape[0]

    elif isinstance(node, Literal):
        return None

    elif isinstance(node, Apply):
        real_lengths = {infer_1d_length(arg) for arg in node.args}
        real_lengths.discard(None)
        if len(real_lengths) > 1:
            raise ValueError(f"1D length mismatch: got {real_lengths}")
        return next(iter(real_lengths), None)

    raise TypeError(f"unsupported node type: {type(node).__name__}")
