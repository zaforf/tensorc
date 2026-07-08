import textwrap
from ops import Ops
from ir import IRLoad, IRLiteral, IRApply

INFIX = {
    Ops.ADD: "+",
    Ops.SUB: "-",
    Ops.MUL: "*",
    Ops.DIV: "/",
}

def emit_kernel(expr, inputs):
    input_params = ", ".join((f"const float* {name}" for name in inputs))
    return textwrap.dedent(f"""
    #include <math.h>

    void kernel(float* out, {input_params}, int n) {{
        for (int i = 0; i < n; i++) {{
            out[i] = {emit_expr(expr)};
        }}
    }}
    """).strip()

def emit_expr(expr):
    if isinstance(expr, IRLoad):
        return f"{expr.name}[{expr.index}]"

    elif isinstance(expr, IRLiteral):
        return f"{expr.value}f"

    elif isinstance(expr, IRApply):
        args = [emit_expr(arg) for arg in expr.args]

        if expr.op in INFIX:
            return f"({args[0]} {INFIX[expr.op]} {args[1]})"

        if expr.op is Ops.RELU:
            return f"fmaxf({args[0]}, 0.0f)"

        raise NotImplementedError(f"unsupported IR operation: {expr.op}")

    raise TypeError(f"unsupported IR type: {type(expr).__name__}")
