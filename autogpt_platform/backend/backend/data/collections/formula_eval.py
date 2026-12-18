"""A checked formula worked out for one row, from its own values, the values
read through its links and its roll-ups over the rows that link here.

A missing input or a division by zero leaves the cell empty, because a zero
would read as a result; joining text treats a missing part as no text."""

import json
import math
from datetime import date
from typing import Any

from .formula import Node
from .formula_check import Checked
from .model import MAX_TEXT_CHARS, FieldType

Hops = dict[tuple[str, str], Any]
Rollups = dict[str, Any]


def work_out(
    checked: Checked, row: dict[str, Any], hops: Hops, rollups: Rollups
) -> Any:
    value = Evaluator(row, hops, rollups).value(checked.tree)
    return stored(value, checked.type)


def stored(value: Any, kind: FieldType) -> Any:
    """*value* as a cell of *kind* holds it; None for an empty cell."""
    if kind is FieldType.NUMBER:
        if not _is_number(value) or not math.isfinite(value):
            return None
        number = round(float(value), 10)
        return int(number) if number.is_integer() and abs(number) < 1e15 else number
    if kind is FieldType.TEXT:
        return value[:MAX_TEXT_CHARS] if isinstance(value, str) and value else None
    if kind is FieldType.CHECKBOX:
        return value if isinstance(value, bool) else None
    return value if isinstance(value, str) else None


class Evaluator:
    """Counts its steps: one per part visited, so never more than the parts."""

    def __init__(self, row: dict[str, Any], hops: Hops, rollups: Rollups):
        self.row = row
        self.hops = hops
        self.rollups = rollups
        self.steps = 0

    def value(self, node: Node) -> Any:
        self.steps += 1
        if node.op in ("number", "text", "bool"):
            return node.value
        if node.op == "path":
            read = (
                self.row.get(node.path[0])
                if len(node.path) == 1
                else self.hops.get((node.path[0], node.path[1]))
            )
            return _as(read, node.type)
        if node.op == "rollup":
            return self.rollups.get(json.dumps([node.value, *node.path]))
        if node.op == "neg":
            operand = self.value(node.args[0])
            return None if operand is None else -float(operand)
        if node.op == "not":
            return not _truthy(self.value(node.args[0]))
        if node.op == "binary":
            return self._binary(node)
        return self._call(node)

    def _binary(self, node: Node) -> Any:
        op = node.value
        left = self.value(node.args[0])
        if op == "and":
            return _truthy(left) and _truthy(self.value(node.args[1]))
        if op == "or":
            return _truthy(left) or _truthy(self.value(node.args[1]))
        right = self.value(node.args[1])
        if op == "&":
            return _text(left) + _text(right)
        if left is None or right is None:
            return None
        if op in ("+", "-", "*", "/"):
            return _arithmetic(str(op), float(left), float(right))
        return _compare(str(op), _comparable(left), _comparable(right))

    def _call(self, node: Node) -> Any:
        fn = node.value
        if fn == "if":
            chosen = 1 if _truthy(self.value(node.args[0])) else 2
            return self.value(node.args[chosen])
        values = [self.value(arg) for arg in node.args]
        if any(v is None for v in values):
            return None
        if fn == "round":
            places = min(max(int(round(float(values[1]))), 0), 10)
            return round(float(values[0]), places)
        if fn == "abs":
            return abs(float(values[0]))
        if fn == "min":
            return min(values[0], values[1])
        if fn == "max":
            return max(values[0], values[1])
        start, end = _date(values[0]), _date(values[1])
        return None if start is None or end is None else (end - start).days


def _arithmetic(op: str, left: float, right: float) -> float | None:
    if op == "/":
        if right == 0:
            return None
        result = left / right
    else:
        result = (
            left + right if op == "+" else left - right if op == "-" else left * right
        )
    return result if math.isfinite(result) else None


def _compare(op: str, left: Any, right: Any) -> bool:
    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == ">":
        return left > right
    if op == "<=":
        return left <= right
    return left >= right


def _as(value: Any, kind: FieldType | None) -> Any:
    """A read value, or None when it isn't the kind the formula was checked for."""
    if kind is FieldType.CHECKBOX:
        return value is True
    if kind is FieldType.NUMBER:
        return value if _is_number(value) else None
    return value if isinstance(value, str) and value != "" else None


def _comparable(value: Any) -> Any:
    return value.casefold() if isinstance(value, str) else value


def _truthy(value: Any) -> bool:
    return value is True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if _is_number(value):
        number = float(value)
        return str(int(number)) if number.is_integer() else format(number, ".10g")
    return str(value)


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None
