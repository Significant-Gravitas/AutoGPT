import json

import pytest

from forge.utils.exceptions import DataProcessingError

from . import DataProcessorComponent

CSV = "name,age,city\nAnn,31,Rome\nBob,25,Oslo\nCid,140,Rome\n"


@pytest.fixture
def data() -> DataProcessorComponent:
    return DataProcessorComponent()


@pytest.mark.parametrize(
    "path, expected",
    [
        ("users[0].name", "Ann"),
        ("users.1.name", "Bob"),
        ("$.users[-1].name", "Bob"),
        ("first-name", "Eve"),
        ("$schema", "https://example.com"),
        ("matrix[1][0]", 3),
        ("7", "seven"),
        ("", None),
        ("$", None),
    ],
)
def test_query_json(data: DataProcessorComponent, path: str, expected: object):
    document = {
        "users": [{"name": "Ann"}, {"name": "Bob"}],
        "first-name": "Eve",
        "$schema": "https://example.com",
        "matrix": [[1, 2], [3, 4]],
        "7": "seven",
    }
    result = json.loads(data.query_json(json.dumps(document), path))
    assert result == (document if expected is None else expected)


def test_query_json_with_a_list_at_the_top(data: DataProcessorComponent):
    assert data.query_json("[5, 6]", "[1]") == "6"
    with pytest.raises(DataProcessingError, match="Path query failed at '2'"):
        data.query_json("[5, 6]", "[2]")
    with pytest.raises(DataProcessingError, match="Invalid path"):
        data.query_json("[5, 6]", "[1")


@pytest.mark.parametrize(
    "column, operator, value, names",
    [
        ("age", "gt", "30", ["Ann", "Cid"]),  # as numbers
        ("age", "contains", "1", ["Ann", "Cid"]),
        ("age", "ne", "25.0", ["Ann", "Cid"]),
        ("city", "eq", "rome", ["Ann", "Cid"]),
        ("name", "lte", "bob", ["Ann", "Bob"]),
        ("1", "lt", "30", ["Bob"]),  # the second column
    ],
)
def test_filter_csv(
    data: DataProcessorComponent,
    column: str,
    operator: str,
    value: str,
    names: list[str],
):
    rows = json.loads(data.filter_csv(CSV, column, operator, value))
    assert [row["name"] for row in rows] == names


@pytest.mark.parametrize(
    "operation, group_by, expected",
    [
        ("sum", None, 196),
        ("max", "city", {"Rome": 140, "Oslo": 25}),
        ("avg", "2", {"Rome": 85.5, "Oslo": 25}),
        ("count", "city", {"Rome": 2, "Oslo": 1}),
    ],
)
def test_aggregate_csv(
    data: DataProcessorComponent,
    operation: str,
    group_by: str | None,
    expected: object,
):
    result = json.loads(data.aggregate_csv(CSV, "age", operation, group_by))
    assert result["results" if group_by else "result"] == expected


def test_csv_commands_explain_what_is_wrong(data: DataProcessorComponent):
    columns = "There is no column 'Age'. The columns are: name, age, city"
    with pytest.raises(DataProcessingError, match=columns):
        data.filter_csv(CSV, "Age", "gt", "30")
    with pytest.raises(DataProcessingError, match=columns):
        data.aggregate_csv(CSV, "age", "sum", group_by="Age")
    with pytest.raises(DataProcessingError, match="Unknown operator '>'. Use one of"):
        data.filter_csv(CSV, "age", ">", "30")
    with pytest.raises(DataProcessingError, match="Unknown operation 'mean'"):
        data.aggregate_csv(CSV, "age", "mean")
    with pytest.raises(DataProcessingError, match="'city' has no numbers"):
        data.aggregate_csv(CSV, "city", "sum")
    with pytest.raises(DataProcessingError, match="CSV parsing error"):
        data.filter_csv(CSV.replace("\n", "\r"), "age", "gt", "30")
