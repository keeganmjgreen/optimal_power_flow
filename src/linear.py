from pyomo.core.expr import NumericExpression  # type: ignore


def sin(x: NumericExpression) -> NumericExpression:
    return x


def cos(x: NumericExpression) -> float:
    return 1
