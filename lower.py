import numpy as np
from dataclasses import dataclass
from tensor import Node, Input, Literal, Apply
from ir import IRLoad, IRLiteral, IRApply

@dataclass
class IRContext:
    input_names: dict[Node, str] = {}
    inputs: dict[str, np.ndarray] = {}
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
    ctx = IRContext()
    return lower_node(node, ctx), ctx.inputs

def lower_node(node, ctx):
    if isinstance(node, Input):
        name = ctx.name_for_input(node)
        return IRLoad(name)
    elif isinstance(node, Literal):
        value = node.value
        return IRLiteral(value)
    elif isinstance(node, Apply):
        op = node.op
        args = node.args
        return IRApply(op, tuple(lower_node(arg, ctx) for arg in args))