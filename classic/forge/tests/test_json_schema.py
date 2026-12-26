"""Tests for how command parameters are described to the model and checked."""

import pytest

from forge.models.json_schema import JSONSchema

ONE_TO_TEN = JSONSchema(type=JSONSchema.Type.INTEGER, minimum=1, maximum=10)


def test_bounds_are_part_of_the_schema():
    assert ONE_TO_TEN.to_dict() == {"type": "integer", "minimum": 1, "maximum": 10}


def test_bounds_survive_a_round_trip():
    assert JSONSchema.from_dict(ONE_TO_TEN.to_dict()) == ONE_TO_TEN


@pytest.mark.parametrize(
    "value, allowed", [(0, False), (1, True), (10, True), (11, False)]
)
def test_values_outside_the_bounds_are_rejected(value: int, allowed: bool):
    is_valid, errors = ONE_TO_TEN.validate_object(value)

    assert is_valid is allowed
    assert bool(errors) is not allowed
