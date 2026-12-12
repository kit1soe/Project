"""Editable integer formulas used by the simulator and stored with each run."""

import ast
import operator
import random
from dataclasses import dataclass, field


_OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_VARIABLES = {"L", "i", "rank", "start", "period", "q"}


def _compile(text: str, random_allowed: bool = False) -> ast.expr:
    if not text.strip() or len(text) > 160:
        raise ValueError("Введите формулу длиной до 160 символов.")
    try:
        node = ast.parse(text.strip().replace("−", "-").replace("×", "*"), mode="eval").body
    except SyntaxError as exc:
        raise ValueError("Проверьте синтаксис формулы.") from exc

    def validate(part: ast.expr, allow_random: bool = False) -> None:
        if isinstance(part, ast.Constant) and type(part.value) is int and abs(part.value) <= 100_000:
            return
        if isinstance(part, ast.Name) and part.id in _VARIABLES:
            return
        if isinstance(part, ast.UnaryOp) and isinstance(part.op, (ast.UAdd, ast.USub)):
            validate(part.operand)
            return
        if isinstance(part, ast.BinOp) and type(part.op) in _OPERATIONS:
            if isinstance(part.op, (ast.FloorDiv, ast.Mod)) and not (
                isinstance(part.right, ast.Constant) and type(part.right.value) is int and part.right.value > 0
            ):
                raise ValueError("Делитель в // и % должен быть положительным целым числом.")
            validate(part.left)
            validate(part.right)
            return
        if isinstance(part, ast.Call) and isinstance(part.func, ast.Name) and not part.keywords:
            if len(part.args) == 2 and (part.func.id in {"min", "max"} or (allow_random and part.func.id == "randint")):
                for arg in part.args:
                    validate(arg)
                return
        raise ValueError("Допустимы целые числа, переменные, +, −, *, //, %, min, max и randint для q.")

    validate(node, random_allowed)
    return node


def _value(node: ast.expr, values: dict[str, int], rng: random.Random | None = None) -> int:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        return sign * _value(node.operand, values)
    if isinstance(node, ast.BinOp):
        result = _OPERATIONS[type(node.op)](_value(node.left, values), _value(node.right, values))
        return max(-10**9, min(result, 10**9))
    a, b = (_value(arg, values) for arg in node.args)
    if node.func.id == "min":
        return min(a, b)
    if node.func.id == "max":
        return max(a, b)
    layers = values["L"]
    lower = max(1, min(layers, min(a, b)))
    upper = max(1, min(layers, max(a, b)))
    return rng.randint(lower, upper)


@dataclass(frozen=True)
class FormulaSettings:
    first: str = "start"
    period: str = "period"
    precision: str = "randint(4, L)"
    _first: ast.expr = field(init=False, repr=False, compare=False)
    _period: ast.expr = field(init=False, repr=False, compare=False)
    _precision: ast.expr = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for key in ("first", "period", "precision"):
            try:
                tree = _compile(getattr(self, key), random_allowed=key == "precision")
            except ValueError as exc:
                labels = {"first": "Первое появление", "period": "Пауза", "precision": "Разрядность"}
                raise ValueError(f"{labels[key]}: {exc}") from exc
            object.__setattr__(self, "_" + key, tree)

    def first_tick(self, values: dict[str, int]) -> int:
        return max(1, min(10_000, _value(self._first, values)))

    def pause_ticks(self, values: dict[str, int]) -> int:
        return max(1, min(10_000, _value(self._period, values)))

    def random_precision(self, values: dict[str, int], seed: str) -> int:
        return max(1, min(values["L"], _value(self._precision, values, random.Random(seed))))

    def as_dict(self) -> dict[str, str]:
        return {"first": self.first, "period": self.period, "precision": self.precision}
