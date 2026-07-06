from dataclasses import dataclass
from tensor import Ops

class Expr: pass

@dataclass(frozen=True, slots=True)
class IRLoad(Expr):
    name: str
    index: str = "i"

@dataclass(frozen=True, slots=True)
class IRLiteral(Expr):
    value: float

@dataclass(frozen=True, slots=True)
class IRApply(Expr):
    op: Ops
    args: tuple[Expr, ...]
