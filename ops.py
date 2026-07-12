from enum import Enum

class Ops(Enum):
    ADD = ("+", 2, None)
    SUB = ("-", 2, None)
    MUL = ("*", 2, None)
    DIV = ("/", 2, None)
    RELU = ("relu", 1, None)
    SUM = ("sum", 1, "0.0")

    @property
    def arity(self):
        return self.value[1]

    @property
    def default(self):
        return self.value[2]
