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
    out_shape = infer_shape(node)
    if out_shape is None:
        raise ValueError("cannot compile scalar-only expression without output length")
    ctx = IRContext()
    expr = lower_node(node, ctx, out_shape)
    return expr, ctx.inputs, out_shape

def lower_node(node, ctx, out_shape):
    if isinstance(node, Input):
        name = ctx.name_for_input(node)
        return IRLoad(name, index_expr(out_shape, node.data.shape))

    elif isinstance(node, Literal):
        value = node.value
        return IRLiteral(value)

    elif isinstance(node, Apply):
        return IRApply(node.op, tuple(lower_node(arg, ctx, out_shape) for arg in node.args))

    raise TypeError(f"unsupported node type: {type(node).__name__}")

# based on final output shape, how do we index for broadcasting?
def index_expr(out_shape, in_shape):
    rank = len(out_shape)
    in_shape = (1,) * (rank - len(in_shape)) + in_shape

    out_strides = row_major_strides(out_shape)
    in_strides = row_major_strides(in_shape)

    terms = []
    for i in range(rank):
        if in_shape[i] == 1:
            continue

        if out_strides[i] == 1:
            out_coord = f"i%{out_shape[i]}"
        else:
            out_coord = f"i/{out_strides[i]}%{out_shape[i]}"
        term = out_coord
        if in_strides[i] != 1:
            term = f"{term}*{in_strides[i]}"
        terms.append(term)

    return "+".join(terms) if terms else "0"

def row_major_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape)-1,-1,-1):
        strides[i] = stride
        stride *= shape[i]
    return strides

# broadcast helper: are these shapes compatible?
def broadcast_shape(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...] | None:
    # dimension padding, right aligned
    rank = max(len(left), len(right))
    left = (1,) * (rank - len(left)) + left
    right = (1,) * (rank - len(right)) + right
    out_shape = [1] * rank

    # dimension compatibility
    for i in range(rank):
        a, b = left[i], right[i]
        if a != b and a != 1 and b != 1:
            return None
        out_shape[i] = max(a, b)
    return tuple(out_shape)

# infer output shape of IR node
def infer_shape(node) -> tuple[int, ...] | None:
    if isinstance(node, Input):
        return node.data.shape

    elif isinstance(node, Literal):
        return None

    elif isinstance(node, Apply):
        shapes = [infer_shape(arg) for arg in node.args]
        real_shapes = [shape for shape in shapes if shape is not None]

        if not real_shapes:
            return None

        out_shape = real_shapes[0]
        for shape in real_shapes[1:]:
            out_shape = broadcast_shape(out_shape, shape)
            if out_shape is None:
                raise ValueError(f"shape mismatch: unable to broadcast {real_shapes}")

        return out_shape

    raise TypeError(f"unsupported node type: {type(node).__name__}")
