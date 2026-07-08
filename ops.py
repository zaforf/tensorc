from enum import Enum

class Ops(Enum):
    ADD = ("+", 2)
    SUB = ("-", 2)
    MUL = ("*", 2)
    DIV = ("/", 2)
    RELU = ("relu", 1)

    @property
    def arity(self):
        return self.value[1]
