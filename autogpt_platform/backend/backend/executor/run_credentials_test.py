"""The run resolver's guards (`backend.executor.run_credentials`); how a run
reads a team's or the organization's connection end to end is in
`run_credentials_db_test.py`."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_mock import MockerFixture

from backend.executor.run_credentials import shared_source
from backend.integrations.credentials_store import exa_credentials


@pytest.mark.parametrize(
    ("organization_id", "credentials_id"),
    [(None, "cred-1"), ("org-1", exa_credentials.id)],
    ids=["no organization", "platform key"],
)
@pytest.mark.asyncio
async def test_no_shared_lookup_without_an_organization_or_for_a_platform_key(
    mocker: MockerFixture, organization_id: str | None, credentials_id: str
):
    """A run outside any organization has no team's or organization's
    connection to read, and a platform key is never one: neither is looked
    up."""
    lookup = AsyncMock(return_value=None)
    mocker.patch(
        "backend.executor.run_credentials.shared_credential_access_db",
        return_value=MagicMock(get_usable_shared_credential=lookup),
    )

    source = await shared_source(MagicMock(), "user-1", organization_id, credentials_id)

    assert source is None
    lookup.assert_not_awaited()
