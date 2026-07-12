import numpy as np
from dataclasses import dataclass, field
from node import Input, Literal, Apply, Reduce
from ir import IRLoad, IRLiteral, IRApply, IRReduce

@dataclass
class IRContext:
    input_names: dict[int, str] = field(default_factory=dict)
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    counter: int = 0
    temp_counter: int = 0

    def name_for_input(self, node):
        if id(node) not in self.input_names:
            name = "x" + str(self.counter)
            self.input_names[id(node)] = name
            self.inputs[name] = node.data
            self.counter += 1
        return self.input_names[id(node)]

    def fresh_name(self, prefix):
        name = prefix + str(self.temp_counter)
        self.temp_counter += 1
        return name

def lower(tensor):
    node = tensor.node
    out_shape = infer_shape(node)
    if out_shape is None:
        raise ValueError("cannot compile scalar-only expression without output length")
    ctx = IRContext()
    expr = lower_node(node, ctx, out_shape)
    return expr, ctx.inputs, out_shape

def lower_node(node, ctx, out_shape, index_var="i"):
    if isinstance(node, Input):
        name = ctx.name_for_input(node)
        return IRLoad(name, index_expr(out_shape, node.data.shape, index_var))

    elif isinstance(node, Literal):
        value = node.value
        return IRLiteral(value)

    elif isinstance(node, Apply):
        return IRApply(node.op, tuple(lower_node(arg, ctx, out_shape, index_var) for arg in node.args))

    elif isinstance(node, Reduce):
        arg_shape = infer_shape(node.arg)
        assert arg_shape is not None
        result_shape = remove_axis(arg_shape, node.axis)
        parent_index = index_var
        reduce_index = ctx.fresh_name("k")
        result_index = ctx.fresh_name("r")
        arg_index = ctx.fresh_name("j")
        reduce_size = arg_shape[node.axis]
        return IRReduce(
            op=node.op,
            arg=lower_node(node.arg, ctx, arg_shape, index_var=arg_index),
            reduce_var=reduce_index,
            reduce_size=reduce_size,
            result_var=result_index,
            result_index=index_expr(out_shape, result_shape, index_var=parent_index),
            index_var=arg_index,
            index_expr=pre_reduce_index_expr(result_shape, arg_shape, node.axis, out_var=result_index, reduce_var=reduce_index),
            accumulator=ctx.fresh_name("acc")
        )

    raise TypeError(f"unsupported node type: {type(node).__name__}")

def pre_reduce_index_expr(out_shape, pre_shape, axis, out_var="i", reduce_var="k"):
    pre_strides = row_major_strides(pre_shape)
    out_strides = row_major_strides(out_shape)

    terms = []
    out_dim = 0
    for dim in range(len(pre_shape)):
        if dim == axis:
            coord = reduce_var
        else:
            coord = index_coord(out_var, out_shape[out_dim], out_strides[out_dim])
            out_dim += 1

        if pre_strides[dim] != 1:
            coord = f"{coord}*{pre_strides[dim]}"
        terms.append(coord)

    return "+".join(terms) if terms else "0"

# based on final output shape, how do we index for broadcasting?
def index_expr(out_shape, in_shape, index_var="i"):
    offset = len(out_shape) - len(in_shape)
    out_strides = row_major_strides(out_shape)
    in_strides = row_major_strides(in_shape)

    terms = []
    for dim in range(len(out_shape)):
        in_dim = dim - offset
        if in_dim < 0:
            continue

        in_size = in_shape[in_dim]
        if in_size == 1:
            continue

        term = index_coord(index_var, out_shape[dim], out_strides[dim])
        if in_strides[in_dim] != 1:
            term = f"{term}*{in_strides[in_dim]}"
        terms.append(term)

    return "+".join(terms) if terms else "0"

def index_coord(index_var, dim, stride):
    return f"{index_var}%{dim}" if stride == 1 else f"{index_var}/{stride}%{dim}"

def row_major_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape)-1,-1,-1):
        strides[i] = stride
        stride *= shape[i]
    return tuple(strides)

def remove_axis(shape, axis):
    return tuple(d for i, d in enumerate(shape) if i != axis)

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

    elif isinstance(node, Reduce):
        in_shape = infer_shape(node.arg)
        if in_shape is None:
            raise ValueError("cannot reduce scalar-only expression")
        return remove_axis(in_shape, node.axis)

    raise TypeError(f"unsupported node type: {type(node).__name__}")
