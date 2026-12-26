import json

import pytest

from forge.utils.exceptions import CommandExecutionError

from . import MathUtilsComponent


@pytest.mark.parametrize(
    "expression, result",
    [
        ("2**10 + sqrt(16)", 1028),
        ("pow(2, 0.5) ** 2", 2),
        ("2**-1", 0.5),
        ("(-1)**99999", -1),
        ("2**9999 % 7", 1),
        ("pow(2, 99999, 7)", 1),
    ],
)
def test_calculate(expression: str, result: float):
    output = json.loads(MathUtilsComponent().calculate(expression))
    assert output["result"] == pytest.approx(result)


@pytest.mark.parametrize("expression", ["9**9**9", "pow(9, 9**9)", "[0] * 10**10"])
def test_calculations_without_a_useful_result_end_at_once(expression: str):
    with pytest.raises(CommandExecutionError, match="too large|Only numbers"):
        MathUtilsComponent().calculate(expression)
