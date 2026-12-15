"""A removal that fails, and whose undo stays busy for its whole limit, leaves
the membership suspended: that is logged as an error, naming the organization
and the member, since nothing else records it (`member_removal`)."""

import logging
from collections.abc import Iterator
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from backend.api.features.orgs import member_removal
from backend.util.exceptions import OrganizationBusyError


@pytest.fixture
def errors() -> Iterator[list[logging.LogRecord]]:
    """The errors the removal logs. The handler sits on the module's own
    logger: under the app's logging config, caplog's root handler sees
    nothing."""
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    target = logging.getLogger(member_removal.__name__)
    handler = _Collect(level=logging.ERROR)
    target.addHandler(handler)
    try:
        yield records
    finally:
        target.removeHandler(handler)


@pytest.fixture
def a_removal_that_fails_and_stays_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting succeeds, clearing the member's part fails, and giving the
    membership back is refused busy on every try; no time to try again."""
    monkeypatch.setattr(member_removal, "FINISHING_BUSY_LIMIT", timedelta(0))
    monkeypatch.setattr(
        member_removal,
        "_clear_their_part",
        AsyncMock(side_effect=RuntimeError("clearing failed")),
    )
    monkeypatch.setattr(member_removal.org_db, "start_org_member_removal", AsyncMock())
    monkeypatch.setattr(
        member_removal.team_db,
        "start_team_member_removal",
        AsyncMock(return_value="org-1"),
    )
    for step in (
        (member_removal.org_db, "restore_org_member"),
        (member_removal.team_db, "restore_team_member"),
    ):
        monkeypatch.setattr(*step, AsyncMock(side_effect=OrganizationBusyError()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("a_removal_that_fails_and_stays_busy")
@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_an_undo_that_stays_busy_is_logged_with_who_and_where(
    removal: str, errors: list[logging.LogRecord]
):
    with pytest.raises(OrganizationBusyError):
        if removal == "organization":
            await member_removal.remove_org_member("org-1", "user-1", "admin-1")
        else:
            await member_removal.remove_team_member(
                "team-1", "user-1", org_id="org-1", requesting_user_id="admin-1"
            )

    logged = [record.getMessage() for record in errors]
    assert len(logged) == 1
    assert all(part in logged[0] for part in ("org-1", "user-1", "left suspended"))
    assert ("team-1" in logged[0]) == (removal == "team")
