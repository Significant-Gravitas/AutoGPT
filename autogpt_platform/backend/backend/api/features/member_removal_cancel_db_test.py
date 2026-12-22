"""A removal cancelled once its last step has committed, as when the cancel
lands while that step's answer is on its way back. The removal is done, so
there is nothing to give back: the membership stays gone, the member's keys
there are revoked with it, in that step's own transaction, and nothing is
logged as a membership left suspended.

Lives outside ``orgs/``, whose conftest stubs out the ``server`` fixture these
tests need for Postgres."""

import asyncio
import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock

import prisma.models
import pytest
from prisma.enums import APIKeyPermission, APIKeyStatus

from backend.api.features.member_removal_busy_db_test import (
    Removal,
    _membership,
    _removal,
    _shared_organization,
    people,
)
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal, team_db
from backend.data.auth import api_key

__all__ = ["people"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]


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


@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_a_removal_cancelled_as_its_last_step_commits_stays_done(
    removal: Removal,
    people: list[str],
    monkeypatch: pytest.MonkeyPatch,
    errors: list[logging.LogRecord],
):
    org, team, owner, member = await _shared_organization(people)
    made, _ = await api_key.create_api_key(
        name="removal",
        user_id=member,
        permissions=[APIKeyPermission.READ_GRAPH],
        organization_id=org,
        team_id_restriction=team if removal == "team" else None,
    )
    monkeypatch.setattr(member_removal, "_clear_their_part", AsyncMock())
    monkeypatch.setattr(orgs_db, "assert_no_owned_schedules", AsyncMock())
    module, name = (
        (orgs_db, "finalize_org_member_removal")
        if removal == "organization"
        else (team_db, "finalize_team_member_removal")
    )
    finalize = getattr(module, name)
    committed = asyncio.Event()

    async def committed_then_answered_late(*args: Any, **kwargs: Any) -> None:
        await finalize(*args, **kwargs)
        committed.set()
        await asyncio.Event().wait()  # the answer, still on its way

    monkeypatch.setattr(module, name, committed_then_answered_late)

    removing = asyncio.create_task(_removal(removal, org, team, owner, member))
    try:
        async with asyncio.timeout(60):
            await committed.wait()
            removing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await removing
    finally:
        removing.cancel()
        await asyncio.gather(removing, return_exceptions=True)

    key = await prisma.models.APIKey.prisma().find_unique(where={"id": made.id})
    assert {
        "membership": await _membership(removal, org, team, member),
        "key": key and key.status,
        "errors": [record.getMessage() for record in errors],
    } == {"membership": None, "key": APIKeyStatus.REVOKED, "errors": []}
