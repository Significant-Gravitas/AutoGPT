"""What narrows a wallet's history to some of its charges.

A filter only ever leaves charges out. It is asked of each charge as its reader
is shown it, after their view has picked the charges they see
(`backend.data.spend_view`), so what is left is in the list without it too, the
same to the credit. A team or person the reader may not see, and one that
doesn't exist, both leave nothing.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from backend.data.credit_history.cursor import as_utc


class ChargeFilter(BaseModel):
    model_config = ConfigDict(frozen=True)

    # The charges for work in this team, or for work in none.
    team_id: str | None = None
    in_no_team: bool = False
    # The charges for this person's work.
    person_id: str | None = None
    # The charges whose latest entry is from then on.
    since: datetime | None = None

    @field_validator("since")
    @classmethod
    def in_utc(cls, value: datetime | None) -> datetime | None:
        try:
            return as_utc(value) if value is not None else None
        except OverflowError as e:
            raise ValueError("That time is outside the range of dates") from e

    @model_validator(mode="after")
    def one_place(self) -> "ChargeFilter":
        if self.team_id is not None and self.in_no_team:
            raise ValueError("Ask for one team's charges or for those in none")
        return self

    @property
    def by_team_or_person(self) -> bool:
        """Whether it keeps usage only: money added is no one's charge."""
        return self.team_id is not None or self.in_no_team or self.person_id is not None

    @property
    def key(self) -> str:
        """What tells it from another filter; empty for one that keeps every
        charge."""
        if self == EVERY_CHARGE:
            return ""
        return self.model_dump_json(exclude_defaults=True)


EVERY_CHARGE = ChargeFilter()
