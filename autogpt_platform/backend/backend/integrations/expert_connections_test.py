from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pytest_mock import MockerFixture

from backend.executor import utils as execution
from backend.integrations import expert_connections
from backend.integrations.credential_scope import (
    PersonalConnectionsClosedError,
    TeamExpertActor,
    acting_as,
)
from backend.util.exceptions import ExpertNotFoundError
from backend.util.service import MissingRouteError


@pytest.fixture
def asked(mocker: MockerFixture) -> AsyncMock:
    """The database manager's answer to whose an expert is."""
    expert_connections._is_team_expert.cache_clear()
    db = MagicMock(is_team_expert=AsyncMock())
    mocker.patch.object(
        expert_connections, "team_expert_connections_db", return_value=db
    )
    return db.is_team_expert


@pytest.mark.asyncio
async def test_whose_an_expert_is_is_asked_again_when_the_answer_is_lost(
    asked: AsyncMock,
) -> None:
    asked.side_effect = [httpx.ConnectError("gone"), False]

    assert await expert_connections.team_expert_actor("user", "lost-answer") is None
    assert asked.await_count == 2


@pytest.mark.asyncio
async def test_a_person_waits_a_moment_at_most_for_whose_an_expert_is(
    asked: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every tool call and step of a person's own expert asks it too."""
    asked.side_effect = httpx.ConnectError("gone")
    waited = AsyncMock()
    retrying = expert_connections._is_team_expert.__wrapped__.retry
    monkeypatch.setattr(retrying, "sleep", waited)

    with pytest.raises(httpx.ConnectError):
        await expert_connections.team_expert_actor("user", "no-answer")
    assert asked.await_count == 2
    [wait] = waited.await_args_list
    assert wait.args[0] <= 0.5


@pytest.mark.asyncio
async def test_nobody_starts_work_with_a_teams_expert(asked: AsyncMock) -> None:
    asked.side_effect = [True, False]

    with pytest.raises(ExpertNotFoundError):
        await expert_connections.team_expert_actor(None, "a team's")
    assert await expert_connections.team_expert_actor(None, "a person's") is None


@pytest.mark.asyncio
async def test_an_expert_that_is_gone_is_no_teams(asked: AsyncMock) -> None:
    asked.return_value = None

    assert await expert_connections.team_expert_actor("user", "gone") is None


@pytest.mark.asyncio
async def test_an_older_database_manager_lets_only_a_persons_own_expert_work(
    asked: AsyncMock, mocker: MockerFixture
) -> None:
    """It has no route that says whose an expert is, and is asked only once."""
    asked.side_effect = MissingRouteError("is_team_expert", "http://old")
    get_expert = AsyncMock(side_effect=[MagicMock(), None])
    mocker.patch.object(
        expert_connections, "experts_db", return_value=MagicMock(get_expert=get_expert)
    )

    assert await expert_connections.team_expert_actor("user", "theirs") is None
    asked.assert_awaited_once()
    with pytest.raises(ExpertNotFoundError):
        await expert_connections.team_expert_actor("user", "a team's")
    with pytest.raises(ExpertNotFoundError):
        await expert_connections.team_expert_actor(None, "anyone's")


@pytest.mark.parametrize("elsewhere", ["another-org", None])
def test_a_teams_experts_run_reads_connections_in_its_own_organization_only(
    elsewhere: str | None,
) -> None:
    """A run names the organization it reads logins in: a team's expert's never
    names another than its team's, nor its starter's personal one."""
    actor = TeamExpertActor(
        expert_id="expert", organization_id="org", team_id="team", user_id="member"
    )
    with acting_as(actor):
        execution._run_credentials("member", "org")
        with pytest.raises(PersonalConnectionsClosedError):
            execution._run_credentials("member", elsewhere)
    execution._run_credentials("member", elsewhere)
