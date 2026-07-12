from ops import Ops
from ir import IRLoad, IRLiteral, IRApply, IRReduce

INFIX = {
    Ops.ADD: "+",
    Ops.SUB: "-",
    Ops.MUL: "*",
    Ops.DIV: "/",
}

COMBINER = {
    Ops.SUM: lambda old, new: f"{old} + {new}"
}

def indent(lines, t=1):
    return ["    "*t+line for line in lines]

def emit_kernel(expr, inputs):
    input_params = ", ".join((f"const float* {name}" for name in inputs))
    setup, value = emit_value(expr)
    lines = [
        "#include <math.h>",
        "",
        f"void kernel(float* out, {input_params}, int n) {{",
        "    for (int i = 0; i < n; i++) {",
                  *indent(setup, t=2),
        f"        out[i] = {value};",
        "    }",
        "}",
    ]
    return "\n".join(lines)

# return tuple of setup, value
def emit_value(expr) -> tuple[list[str], str]:
    if isinstance(expr, IRLoad):
        return [], f"{expr.name}[{expr.index}]"

    elif isinstance(expr, IRLiteral):
        return [], f"{expr.value}f"

    elif isinstance(expr, IRApply):
        if expr.op in INFIX:
            left_setup, left_value = emit_value(expr.args[0])
            right_setup, right_value = emit_value(expr.args[1])
            return left_setup + right_setup, f"({left_value} {INFIX[expr.op]} {right_value})"

        if expr.op is Ops.RELU:
            setup, value = emit_value(expr.args[0])
            return setup, f"fmaxf({value}, 0.0f)"

        raise NotImplementedError(f"unsupported IR operation: {expr.op}")

    elif isinstance(expr, IRReduce):
        child_setup, child_value = emit_value(expr.arg)

        setup = [
            f"float {expr.accumulator} = {expr.op.default}f;",
            f"int {expr.result_var} = {expr.result_index};",
            f"for (int {expr.reduce_var} = 0; {expr.reduce_var} < {expr.reduce_size}; {expr.reduce_var}++) {{",
            f"    int {expr.index_var} = {expr.index_expr};",
                  *indent(child_setup),
            f"    {expr.accumulator} = {COMBINER[expr.op](expr.accumulator, child_value)};",
            "}",
        ]
        return setup, expr.accumulator

    raise TypeError(f"unsupported IR type: {type(expr).__name__}")
