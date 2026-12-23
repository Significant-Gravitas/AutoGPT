"""Tests for the Team page's setup card: what each pending workflow is missing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from pydantic import SecretStr

from backend.api.features.experts import setup
from backend.data.model import APIKeyCredentials, CredentialsFieldInfo


def _api_key_credential(credential_id: str, provider: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=credential_id,
        provider=provider,
        api_key=SecretStr("key"),
        title=f"{provider} key",
    )


def _field(provider: str, required: bool = True):
    info = CredentialsFieldInfo(
        credentials_provider=frozenset({provider}),
        credentials_types=frozenset({"api_key"}),
    )
    return (info, set(), required)


def _workflow(**overrides) -> SimpleNamespace:
    values = {
        "id": "wf-1",
        "scheduleCron": "0 9 * * 1",
        "scheduleId": None,
        "libraryAgentId": "lib-1",
        "LibraryAgent": SimpleNamespace(
            agentGraphId="g1",
            agentGraphVersion=1,
            name=None,
            AgentGraph=SimpleNamespace(name="SEO Audit"),
        ),
        "StoreListingVersion": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _expert(*workflows: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        id="expert-1", name="Maria", avatarUrl=None, Workflows=list(workflows)
    )


def _arrange(
    mocker: pytest_mock.MockFixture,
    *,
    experts: list[SimpleNamespace],
    credentials: list[APIKeyCredentials],
    allowed: list[str],
    fields: dict,
    required_inputs: list[str] | None = None,
) -> None:
    # The owner's own workspace, live: setup lists what that workspace needs.
    mocker.patch.object(
        setup,
        "get_user_default_team",
        new=AsyncMock(return_value=("org-owner", "team-owner")),
    )
    mocker.patch.object(
        setup, "has_live_resource_access", new=AsyncMock(return_value=True)
    )
    expert_client = mocker.MagicMock()
    expert_client.find_many = AsyncMock(return_value=experts)
    mocker.patch.object(
        setup.prisma.models.Expert, "prisma", return_value=expert_client
    )
    mocker.patch.object(
        setup, "_user_credentials", new=AsyncMock(return_value=credentials)
    )
    mocker.patch.object(
        setup, "expert_allowed_credential_ids", new=AsyncMock(return_value=allowed)
    )
    mocker.patch(
        "backend.data.graph.get_graph",
        new=AsyncMock(
            return_value=SimpleNamespace(
                regular_credentials_inputs=fields,
                input_schema={
                    "properties": {},
                    "required": required_inputs or [],
                },
            )
        ),
    )


@pytest.mark.asyncio
async def test_each_graph_is_read_in_the_organization_setup_lists(
    mocker: pytest_mock.MockFixture,
):
    """A hired expert's marketplace workflow sits in its organization's
    library, which a read without that organization doesn't find. Read there,
    the row names the service to connect instead of the bare workflow."""
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={},
    )
    graph = SimpleNamespace(
        regular_credentials_inputs={"notion": _field("notion")},
        input_schema={"properties": {}, "required": []},
    )

    async def get_graph(*_args, organization_id: str | None = None, **_kwargs):
        return graph if organization_id == "org-owner" else None

    mocker.patch("backend.data.graph.get_graph", new=get_graph)

    [item] = await setup.list_setup_items("user-1")

    assert (item.resolution, item.providers) == ("connect", ["notion"])


@pytest.mark.asyncio
async def test_lists_nothing_when_every_workflow_has_its_schedule(
    mocker: pytest_mock.MockFixture,
):
    _arrange(
        mocker,
        experts=[_expert(_workflow(scheduleId="sched-1"))],
        credentials=[],
        allowed=[],
        fields={"notion": _field("notion")},
    )

    assert await setup.list_setup_items("user-1") == []


@pytest.mark.asyncio
async def test_connect_when_the_user_has_no_matching_credential(
    mocker: pytest_mock.MockFixture,
):
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={"notion": _field("notion")},
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "connect"
    assert item.providers == ["notion"]
    assert item.credential_id is None
    assert item.workflow_name == "SEO Audit"
    assert item.expert_name == "Maria"


@pytest.mark.asyncio
async def test_allow_when_a_credential_exists_but_the_expert_may_not_use_it(
    mocker: pytest_mock.MockFixture,
):
    """The fix is a grant, not a new connection, so the row carries the id."""
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[_api_key_credential("cred-notion", "notion")],
        allowed=[],
        fields={"notion": _field("notion")},
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "allow"
    assert item.credential_id == "cred-notion"


@pytest.mark.asyncio
async def test_a_reachable_credential_leaves_only_the_missing_schedule(
    mocker: pytest_mock.MockFixture,
):
    """Nothing credential-shaped is missing, so the user gets the workflow."""
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[_api_key_credential("cred-notion", "notion")],
        allowed=["cred-notion"],
        fields={"notion": _field("notion")},
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "workflow"
    assert item.providers == []
    assert item.library_agent_id == "lib-1"


@pytest.mark.asyncio
async def test_optional_credentials_never_block(mocker: pytest_mock.MockFixture):
    """The scheduler skips a node whose optional credential is unset."""
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={"notion": _field("notion", required=False)},
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "workflow"


@pytest.mark.asyncio
async def test_a_graph_that_fails_to_load_still_reports_the_workflow(
    mocker: pytest_mock.MockFixture,
):
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={},
    )
    mocker.patch(
        "backend.data.graph.get_graph",
        new=AsyncMock(side_effect=RuntimeError("db is down")),
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "workflow"


@pytest.mark.asyncio
async def test_an_input_only_the_user_can_supply_gets_its_own_row(
    mocker: pytest_mock.MockFixture,
):
    """The newsletter's recipient: named, so the row says what to fill in."""
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={},
        required_inputs=["Email Address"],
    )

    [item] = await setup.list_setup_items("user-1")

    assert item.resolution == "inputs"
    assert item.missing_inputs == ["Email Address"]
    assert item.library_agent_id == "lib-1"


@pytest.mark.asyncio
async def test_a_missing_credential_and_a_missing_input_are_separate_rows(
    mocker: pytest_mock.MockFixture,
):
    _arrange(
        mocker,
        experts=[_expert(_workflow())],
        credentials=[],
        allowed=[],
        fields={"notion": _field("notion")},
        required_inputs=["Email Address"],
    )

    items = await setup.list_setup_items("user-1")

    assert [item.resolution for item in items] == ["connect", "inputs"]
