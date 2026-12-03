from typing import Annotated

from pydantic import StringConstraints, TypeAdapter

MAX_SCHEDULE_NAME_LENGTH = 200
WORKFLOW_SCHEDULE_FORMAT = (
    "Five-field Unix cron or @every Nm for a fixed interval of 1 to 60 minutes."
)

ScheduleName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=MAX_SCHEDULE_NAME_LENGTH,
        pattern=r"\S",
    ),
]
_schedule_name = TypeAdapter(ScheduleName | None)


def normalize_schedule_name(name: str | None) -> str | None:
    return _schedule_name.validate_python(name)
