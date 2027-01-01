"""Reading Deputy's records.

Only the fields named here are read, so what Deputy sends beside them (shift
and timesheet costs, birth dates, photos) goes no further.
"""

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic.alias_generators import to_camel, to_pascal


class _Reply(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def _empty_means_unset(cls, value: object, info: ValidationInfo) -> object:
        """Deputy sends null for an unset field and [] for an unset object."""
        field = cls.model_fields[info.field_name or ""]
        if value is not None and value != []:
            return value
        if field.is_required():
            return value
        return field.get_default(call_default_factory=True)


class DeputyRecord(_Reply):
    """A record of the Resource API, whose fields are named LikeThis."""

    model_config = ConfigDict(alias_generator=to_pascal)


class V2Record(_Reply):
    """Part of a reply from the V2 API, whose fields are named likeThis."""

    model_config = ConfigDict(alias_generator=to_camel)


class PersonInfo(DeputyRecord):
    display_name: str = ""


class AreaInfo(DeputyRecord):
    operational_unit_name: str = ""
    company: int = 0
    company_name: str = ""


class LocationInfo(DeputyRecord):
    company_name: str = ""


class RelatedInfo(DeputyRecord):
    """The names Deputy sends along with a shift or a timesheet."""

    employee_info: PersonInfo = Field(default_factory=PersonInfo)
    operational_unit_info: AreaInfo = Field(default_factory=AreaInfo)


class WorkRecord(DeputyRecord):
    """What a shift and a timesheet have in common."""

    id: int
    date: str = ""
    start_time: int = 0
    end_time: int = 0
    start_time_localized: str = ""
    end_time_localized: str = ""
    total_time: float = 0
    # Deputy's name for an area of a location.
    operational_unit: int = 0
    employee: int = 0
    related: RelatedInfo = Field(default_factory=RelatedInfo, alias="_DPMetaData")

    @property
    def day(self) -> str:
        return self.date[:10]

    @property
    def start(self) -> str:
        return moment(self.start_time_localized, self.start_time)

    @property
    def end(self) -> str:
        return moment(self.end_time_localized, self.end_time)


def moment(localized: str, unix: int) -> str:
    """The time as Deputy shows it at the location, or else in UTC."""
    if localized or not unix:
        return localized
    return datetime.fromtimestamp(unix, timezone.utc).isoformat()
