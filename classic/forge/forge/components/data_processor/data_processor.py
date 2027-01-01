import contextlib
import csv
import io
import json
import logging
import operator as op
import re
from typing import Any, Callable, Iterator, Optional

from pydantic import BaseModel, Field

from forge.agent.components import ConfigurableComponent
from forge.agent.protocols import CommandProvider, DirectiveProvider
from forge.command import Command, command
from forge.models.json_schema import JSONSchema
from forge.utils.exceptions import DataProcessingError

logger = logging.getLogger(__name__)

COMPARISONS: dict[str, Callable[[Any, Any], bool]] = {
    "eq": op.eq,
    "ne": op.ne,
    "gt": op.gt,
    "lt": op.lt,
    "gte": op.ge,
    "lte": op.le,
    "contains": op.contains,
}
AGGREGATIONS: dict[str, Callable[[list[float]], float]] = {
    "sum": sum,
    "avg": lambda numbers: sum(numbers) / len(numbers),
    "min": min,
    "max": max,
    "count": len,
}


class DataProcessorConfiguration(BaseModel):
    max_json_depth: int = Field(
        default=10, description="Maximum nesting depth for JSON parsing"
    )
    max_csv_rows: int = Field(
        default=10000, description="Maximum rows to process in CSV operations"
    )


class DataProcessorComponent(
    DirectiveProvider,
    CommandProvider,
    ConfigurableComponent[DataProcessorConfiguration],
):
    """Provides commands to parse, transform, and query structured data."""

    config_class = DataProcessorConfiguration

    def __init__(self, config: Optional[DataProcessorConfiguration] = None):
        ConfigurableComponent.__init__(self, config)

    def get_resources(self) -> Iterator[str]:
        yield "Ability to parse and manipulate JSON and CSV data."

    def get_commands(self) -> Iterator[Command]:
        yield self.parse_json
        yield self.format_json
        yield self.query_json
        yield self.parse_csv
        yield self.filter_csv
        yield self.aggregate_csv

    @command(
        ["parse_json", "validate_json"],
        "Parse and validate a JSON string, returning a structured representation.",
        {
            "json_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The JSON string to parse",
                required=True,
            ),
        },
    )
    def parse_json(self, json_string: str) -> str:
        """Parse and validate a JSON string.

        Args:
            json_string: The JSON string to parse

        Returns:
            str: Parsed JSON as formatted string with type information
        """
        try:
            data = json.loads(json_string)

            # Provide type information
            result = {
                "valid": True,
                "type": type(data).__name__,
                "data": data,
            }

            if isinstance(data, list):
                result["length"] = len(data)
            elif isinstance(data, dict):
                result["keys"] = list(data.keys())

            return json.dumps(result, indent=2)

        except json.JSONDecodeError as e:
            return json.dumps(
                {
                    "valid": False,
                    "error": str(e),
                    "line": e.lineno,
                    "column": e.colno,
                },
                indent=2,
            )

    @command(
        ["format_json", "pretty_print_json"],
        "Format JSON with proper indentation for readability.",
        {
            "json_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The JSON string to format",
                required=True,
            ),
            "indent": JSONSchema(
                type=JSONSchema.Type.INTEGER,
                description="Number of spaces for indentation (default: 2)",
                minimum=0,
                maximum=8,
                required=False,
            ),
        },
    )
    def format_json(self, json_string: str, indent: int = 2) -> str:
        """Format JSON with proper indentation.

        Args:
            json_string: The JSON string to format
            indent: Number of spaces for indentation

        Returns:
            str: Formatted JSON string
        """
        try:
            data = json.loads(json_string)
            return json.dumps(data, indent=indent, ensure_ascii=False)
        except json.JSONDecodeError as e:
            raise DataProcessingError(f"Invalid JSON: {e}")

    def _query_path(self, data: Any, path: str) -> Any:
        """Query JSON data using a dot-notation path with array support.

        Args:
            data: The data to query
            path: Path like "users[0].name" or "config.settings.enabled"

        Returns:
            The value at the path
        """
        result = data
        path = re.sub(r"^\$(?=[.\[]|$)", "", path)  # stands for the whole document
        if not re.fullmatch(r"((^|\.)[^.\[\]]+|\[-?\d+\])*", path):
            raise DataProcessingError(f"Invalid path '{path}'")
        # "users[0].name" consists of "users", "[0]" and "name"
        for segment in re.findall(r"\[-?\d+\]|[^.\[\]]+", path):
            key = segment.strip("[]")
            try:
                if isinstance(result, dict):
                    result = result[key]
                elif isinstance(result, list):
                    result = result[int(key)]
                else:
                    raise DataProcessingError(
                        f"Cannot access '{key}' on {type(result).__name__}"
                    )
            except (KeyError, IndexError, ValueError) as e:
                raise DataProcessingError(f"Path query failed at '{key}': {e}")

        return result

    @command(
        ["query_json", "json_path"],
        "Query JSON data using a dot-notation path (e.g., 'users[0].name').",
        {
            "json_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The JSON string to query",
                required=True,
            ),
            "path": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Path to query (e.g., 'data.users[0].email')",
                required=True,
            ),
        },
    )
    def query_json(self, json_string: str, path: str) -> str:
        """Query JSON using dot-notation path.

        Args:
            json_string: The JSON string to query
            path: The path to query

        Returns:
            str: The value at the path as JSON
        """
        try:
            data = json.loads(json_string)
            result = self._query_path(data, path)
            return json.dumps(result, indent=2)
        except json.JSONDecodeError as e:
            raise DataProcessingError(f"Invalid JSON: {e}")

    @command(
        ["parse_csv", "csv_to_json"],
        "Parse CSV string into JSON array of objects.",
        {
            "csv_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The CSV string to parse",
                required=True,
            ),
            "has_header": JSONSchema(
                type=JSONSchema.Type.BOOLEAN,
                description="Whether the first row is a header (default: True)",
                required=False,
            ),
            "delimiter": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Field delimiter (default: ',')",
                required=False,
            ),
        },
    )
    def parse_csv(
        self, csv_string: str, has_header: bool = True, delimiter: str = ","
    ) -> str:
        """Parse CSV string into JSON.

        Args:
            csv_string: The CSV string to parse
            has_header: Whether first row is header
            delimiter: Field delimiter

        Returns:
            str: JSON array of objects or arrays
        """
        try:
            reader = csv.reader(io.StringIO(csv_string), delimiter=delimiter)
            rows = list(reader)

            if len(rows) > self.config.max_csv_rows:
                raise DataProcessingError(
                    f"CSV exceeds maximum of {self.config.max_csv_rows} rows"
                )

            if not rows:
                return json.dumps([])

            if has_header:
                headers = rows[0]
                data = [dict(zip(headers, row)) for row in rows[1:]]
            else:
                data = rows

            return json.dumps(data, indent=2)

        except csv.Error as e:
            raise DataProcessingError(f"CSV parsing error: {e}")

    @command(
        ["filter_csv", "csv_filter"],
        "Filter CSV rows based on a column condition.",
        {
            "csv_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The CSV string to filter",
                required=True,
            ),
            "column": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Column name or index to filter on",
                required=True,
            ),
            "operator": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Comparison operator",
                enum=list(COMPARISONS),
                required=True,
            ),
            "value": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Value to compare against",
                required=True,
            ),
        },
    )
    def filter_csv(
        self,
        csv_string: str,
        column: str,
        operator: str,
        value: str,
    ) -> str:
        """Filter CSV rows based on a column condition.

        Args:
            csv_string: The CSV string to filter
            column: Column name or index
            operator: Comparison operator
            value: Value to compare against

        Returns:
            str: Filtered CSV as JSON
        """
        if operator not in COMPARISONS:
            raise DataProcessingError(
                f"Unknown operator '{operator}'. Use one of: {', '.join(COMPARISONS)}"
            )
        compare = COMPARISONS[operator]
        column = self._find_column(csv_string, column)

        def matches(cell: str) -> bool:
            if operator != "contains":
                try:
                    return compare(float(cell), float(value))
                except ValueError:
                    pass
            return compare(cell.lower(), value.lower())

        rows = json.loads(self.parse_csv(csv_string))
        filtered = [row for row in rows if column in row and matches(row[column])]
        return json.dumps(filtered, indent=2)

    def _find_column(self, csv_string: str, column: str) -> str:
        """Get the name of a column from its name or index."""
        try:
            columns = next(csv.reader(io.StringIO(csv_string)), [])
        except csv.Error as e:
            raise DataProcessingError(f"CSV parsing error: {e}")
        if column in columns or not columns:
            return column
        if column.isdecimal() and int(column) < len(columns):
            return columns[int(column)]
        raise DataProcessingError(
            f"There is no column '{column}'. The columns are: {', '.join(columns)}"
        )

    @command(
        ["aggregate_csv", "csv_aggregate"],
        "Aggregate data in a CSV column (sum, avg, min, max, count).",
        {
            "csv_string": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The CSV string to aggregate",
                required=True,
            ),
            "column": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Column name to aggregate",
                required=True,
            ),
            "operation": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Aggregation operation",
                enum=list(AGGREGATIONS),
                required=True,
            ),
            "group_by": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Optional column to group by",
                required=False,
            ),
        },
    )
    def aggregate_csv(
        self,
        csv_string: str,
        column: str,
        operation: str,
        group_by: str | None = None,
    ) -> str:
        """Aggregate data in a CSV column.

        Args:
            csv_string: The CSV string to aggregate
            column: Column name to aggregate
            operation: Aggregation operation
            group_by: Optional grouping column

        Returns:
            str: Aggregation result as JSON
        """
        if operation not in AGGREGATIONS:
            raise DataProcessingError(
                f"Unknown operation '{operation}'. "
                f"Use one of: {', '.join(AGGREGATIONS)}"
            )
        column = self._find_column(csv_string, column)

        def aggregate(cells: list[str | None]) -> float | None:
            if operation == "count":
                return len(cells)
            numbers = []
            for cell in cells:
                with contextlib.suppress(ValueError):
                    numbers.append(float(cell or ""))
            return AGGREGATIONS[operation](numbers) if numbers else None

        rows = json.loads(self.parse_csv(csv_string))
        if not rows:
            return json.dumps({"result": None, "error": "No data"})

        if group_by:
            group_by = self._find_column(csv_string, group_by)
            groups: dict[str, list[str | None]] = {}
            for row in rows:
                groups.setdefault(row.get(group_by, ""), []).append(row.get(column))
            results = {key: aggregate(cells) for key, cells in groups.items()}
            return json.dumps({"grouped_by": group_by, "results": results}, indent=2)

        result = aggregate([row.get(column) for row in rows])
        if result is None:
            raise DataProcessingError(f"The column '{column}' has no numbers")
        return json.dumps(
            {"column": column, "operation": operation, "result": result}, indent=2
        )
