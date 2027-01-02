from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features import schedule_visibility
from backend.copilot.credential_selection import CredentialPin
from backend.data.model import CredentialsMetaInput
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo

from ._test_data import make_session
from .schedule_duplicates import find_duplicate_followup, find_duplicate_graph_schedule

_USER = "test-user-duplicates"
# Tomorrow's noon: a one-shot only counts while it is still to come.
_NOON = (datetime.now(timezone.utc) + timedelta(days=1)).replace(
    hour=12, minute=0, second=0, microsecond=0
)
_MESSAGE = "Check whether the repo is trending and post if it is."


@pytest.fixture(autouse=True)
def versions(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """What each schedule runs: the version it was made on, unless a test says so."""
    versions = AsyncMock(side_effect=lambda asked: [s.graph_version for s in asked])
    monkeypatch.setattr(
        schedule_visibility,
        "schedule_versions_db",
        lambda: MagicMock(versions_to_run=versions),
    )
    return versions


def _followup(**overrides) -> CopilotTurnJobInfo:
    fields = {
        "schedule_id": "existing",
        "id": "existing",
        "user_id": _USER,
        "session_id": None,
        "message": _MESSAGE,
        "cron": "0 12 * * *",
        "run_at": None,
        "name": "copilot turn (new chat)",
        "credential_pins": {"github": CredentialPin(id="account-1", title="Work")},
        "next_run_time": _NOON.isoformat(),
        "timezone": "America/Chicago",
    }
    fields.update(overrides)
    return CopilotTurnJobInfo(**fields)


def _account(account_id: str) -> CredentialsMetaInput:
    return CredentialsMetaInput(id=account_id, provider="github", type="api_key")


def _graph_schedule(**overrides) -> GraphExecutionJobInfo:
    fields = {
        "schedule_id": "existing",
        "id": "existing",
        "user_id": _USER,
        "graph_id": "graph",
        "graph_version": 2,
        "cron": "0 12 * * *",
        "input_data": {"repo": "Significant-Gravitas/AutoGPT"},
        "input_credentials": {"github": _account("account-1")},
        "name": "Trending check",
        "organization_id": "org-a",
        "team_id": "team-a",
        "next_run_time": _NOON.isoformat(),
        "timezone": "America/Chicago",
    }
    fields.update(overrides)
    return GraphExecutionJobInfo(**fields)


def _scheduler(*jobs) -> MagicMock:
    return MagicMock(get_execution_schedules=AsyncMock(return_value=list(jobs)))


def _session(*, organization_id=None, team_id=None, expert_id=None):
    session = make_session(_USER, expert_id=expert_id)
    session.organization_id = organization_id
    session.team_id = team_id
    return session


async def _find_followup(job, session=None, **request):
    wanted = {
        "message": _MESSAGE,
        "target_session_id": None,
        "cron": "0 12 * * *",
        "run_at": None,
        "timezone": "America/Chicago",
        "credential_pins": {"github": CredentialPin(id="account-1")},
    }
    wanted.update(request)
    return await find_duplicate_followup(
        _scheduler(job), _USER, session or _session(), **wanted
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_overrides",
    [
        pytest.param({}, id="same cron and message"),
        pytest.param(
            {"message": f"  {_MESSAGE.replace(' ', '  ')}\n", "cron": "0  12 * * *"},
            id="only the spacing differs",
        ),
    ],
)
async def test_the_same_recurring_followup_is_a_duplicate(request_overrides):
    found = await _find_followup(_followup(), **request_overrides)
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
async def test_a_one_shot_asked_for_again_minutes_later_is_a_duplicate():
    """The ticket's 12:00 and 12:04: the same "at noon" asked for twice, with
    the delay counted from two moments a few minutes apart."""
    job = _followup(cron=None, run_at=_NOON)
    found = await _find_followup(job, cron=None, run_at=_NOON + timedelta(minutes=4))
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_overrides, request_overrides",
    [
        pytest.param({}, {"cron": "0 17 * * *"}, id="another time"),
        pytest.param({}, {"timezone": "Europe/London"}, id="another timezone"),
        pytest.param({}, {"message": "Check the CI."}, id="another message"),
        pytest.param({}, {"target_session_id": "chat-2"}, id="another chat"),
        pytest.param({"expert_id": "expert-1"}, {}, id="an expert's schedule"),
        pytest.param({"routine_id": "routine-1"}, {}, id="a routine's job"),
        pytest.param(
            {},
            {"credential_pins": {"github": CredentialPin(id="account-2")}},
            id="another account",
        ),
        pytest.param({}, {"credential_pins": {}}, id="no account pinned"),
        pytest.param(
            {"organization_id": "org-a", "team_id": "team-a"},
            {},
            id="another organization",
        ),
        pytest.param(
            {"cron": None, "run_at": _NOON},
            {"cron": None, "run_at": _NOON + timedelta(minutes=30)},
            id="one-shots half an hour apart",
        ),
        pytest.param(
            {"cron": None, "run_at": _NOON},
            {},
            id="a cadence where a one-shot is set",
        ),
        pytest.param(
            {"cron": None, "run_at": datetime.now(timezone.utc) - timedelta(minutes=1)},
            {"cron": None, "run_at": datetime.now(timezone.utc) + timedelta(minutes=1)},
            id="a one-shot already due",
        ),
    ],
)
async def test_a_different_followup_is_not_a_duplicate(
    job_overrides, request_overrides
):
    assert await _find_followup(_followup(**job_overrides), **request_overrides) is None


async def _find_graph_schedule(job, session=None, **request):
    wanted = {
        "graph_id": "graph",
        "graph_version": 2,
        "cron": "0 12 * * *",
        "timezone": "America/Chicago",
        "inputs": {"repo": "Significant-Gravitas/AutoGPT"},
        "input_defaults": {},
        "credentials": {"github": _account("account-1")},
        "tenant": ("org-a", "team-a"),
        "default_tenant": AsyncMock(return_value=("org-a", "team-a")),
    }
    wanted.update(request)
    # A schedule is only seen from a chat in its own organization and team:
    # here the tenant the request names.
    chat = session or _session(organization_id="org-a", team_id="team-a")
    return await find_duplicate_graph_schedule(_scheduler(job), _USER, chat, **wanted)


@pytest.mark.asyncio
async def test_the_same_workflow_schedule_under_another_name_is_a_duplicate():
    found = await _find_graph_schedule(_graph_schedule(name="Daily trending"))
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
async def test_a_schedule_is_compared_by_the_version_it_runs_now(versions: AsyncMock):
    """Made on another version, before its team got this one."""
    versions.side_effect = lambda asked: [2 for _ in asked]
    found = await _find_graph_schedule(_graph_schedule(graph_version=1))
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
async def test_an_input_left_to_its_default_matches_the_default_given():
    """use_defaults stores no value; the run fills the same default in."""
    defaults = {"repo": "Significant-Gravitas/AutoGPT"}
    found = await _find_graph_schedule(
        _graph_schedule(input_data={}), inputs=defaults, input_defaults=defaults
    )
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
async def test_an_input_given_as_nothing_matches_one_left_out():
    found = await _find_graph_schedule(
        _graph_schedule(), inputs={"repo": "Significant-Gravitas/AutoGPT", "x": None}
    )
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
async def test_nothing_given_over_a_default_is_not_the_default():
    found = await _find_graph_schedule(
        _graph_schedule(input_data={"repo": None}),
        input_defaults={"repo": "Significant-Gravitas/AutoGPT"},
    )
    assert found is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_team, matches",
    [
        pytest.param(("org-a", "team-a"), True, id="the requested tenant"),
        pytest.param(("org-b", "team-b"), False, id="another tenant"),
    ],
)
async def test_a_schedule_saved_without_a_tenant_runs_in_the_default_team(
    default_team, matches
):
    default_tenant = AsyncMock(return_value=default_team)
    found = await _find_graph_schedule(
        _graph_schedule(organization_id="", team_id=None),
        # A chat from before organizations, like the schedule.
        session=_session(),
        default_tenant=default_tenant,
    )
    assert (found is not None) is matches
    default_tenant.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_schedule_with_only_a_team_keeps_it():
    default_tenant = AsyncMock(return_value=("org-a", "team-a"))
    found = await _find_graph_schedule(
        _graph_schedule(organization_id="", team_id="team-b"),
        session=_session(team_id="team-b"),
        default_tenant=default_tenant,
    )
    assert found is None
    default_tenant.assert_not_awaited()


@pytest.mark.asyncio
async def test_true_is_not_the_same_input_as_one():
    found = await _find_graph_schedule(
        _graph_schedule(input_data={"repo": "x", "flag": {"on": True}}),
        inputs={"repo": "x", "flag": {"on": 1}},
    )
    assert found is None


@pytest.mark.asyncio
async def test_the_default_team_is_only_looked_up_for_an_untagged_schedule():
    default_tenant = AsyncMock(return_value=("org-a", "team-a"))
    await _find_graph_schedule(_graph_schedule(), default_tenant=default_tenant)
    default_tenant.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_experts_schedule_matches_whatever_tenancy_it_was_moved_to():
    """An expert's jobs are re-homed to her private tenancy when made, so the
    tenant the request names is not what they carry. Her chats run in that
    tenancy too, where her schedules are found."""
    found = await _find_graph_schedule(
        _graph_schedule(expert_id="expert-1", organization_id="private-org"),
        session=_session(
            organization_id="private-org", team_id="team-a", expert_id="expert-1"
        ),
    )
    assert found is not None and found.id == "existing"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_overrides",
    [
        pytest.param({"cron": "0 17 * * *"}, id="another time"),
        pytest.param({"timezone": "UTC"}, id="another timezone"),
        pytest.param({"graph_version": 3}, id="another version"),
        pytest.param({"inputs": {"repo": "other/repo"}}, id="other inputs"),
        pytest.param(
            {"credentials": {"github": _account("account-2")}},
            id="another account",
        ),
        pytest.param({"tenant": ("org-a", "team-b")}, id="another team"),
        pytest.param({"inputs": {}}, id="a missing input with no default"),
    ],
)
async def test_a_different_workflow_schedule_is_not_a_duplicate(request_overrides):
    assert await _find_graph_schedule(_graph_schedule(), **request_overrides) is None
