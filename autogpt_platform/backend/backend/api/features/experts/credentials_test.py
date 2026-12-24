"""Tests for per-expert credential grants and the enforcement they drive."""

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import prisma.models
import pytest
import pytest_mock
from pydantic import SecretStr

from backend.api.features.experts.credentials import (
    _derive_from_workflows,
    _seed_if_needed,
    _to_refs,
    expert_allowed_credential_ids,
    filter_credentials_for_expert,
    settle_credential_seed,
)
from backend.data.model import (
    APIKeyCredentials,
    CredentialsMetaInput,
    OAuth2Credentials,
)
from backend.executor.utils import _enforce_expert_credential_scope


def _api_key_credential(credential_id: str, provider: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=credential_id,
        provider=provider,
        api_key=SecretStr("key"),
        title=f"{provider} key",
    )


class _Grant:
    def __init__(self, credential_id: str, provider: str) -> None:
        self.credentialId = credential_id
        self.provider = provider


def test_refs_drop_grants_whose_credential_was_deleted():
    """A grant pointing at a deleted credential is inert, not renderable.

    Rendering it would claim the expert has access it does not have — the id
    resolves to nothing at enforcement time.
    """
    linkedin = _api_key_credential("cred-linkedin", "linkedin")
    grants = [_Grant("cred-linkedin", "linkedin"), _Grant("cred-gone", "notion")]

    refs = _to_refs(grants, [linkedin])  # type: ignore[arg-type]

    assert [ref.credential_id for ref in refs] == ["cred-linkedin"]
    assert refs[0].provider == "linkedin"


def test_refs_read_title_from_the_live_credential():
    """Titles come from the credential, not the grant, so renames propagate."""
    credential = _api_key_credential("cred-1", "notion")
    credential.title = "Work Notion"

    refs = _to_refs([_Grant("cred-1", "notion")], [credential])  # type: ignore[arg-type]

    assert refs[0].title == "Work Notion"


def test_refs_name_untitled_oauth_accounts_by_their_email():
    """Google and most OAuth sign-ins store no title, so two Google accounts
    listed by provider alone could not be told apart."""
    accounts = [
        OAuth2Credentials(
            id=f"cred-{name}",
            provider="google",
            title=None,
            username=f"{name}@example.com",
            access_token=SecretStr("token"),
            scopes=[],
        )
        for name in ("work", "personal")
    ]

    refs = _to_refs(
        [_Grant("cred-work", "google"), _Grant("cred-personal", "google")],  # type: ignore[arg-type]
        accounts,
    )

    assert [ref.title for ref in refs] == [
        "work@example.com",
        "personal@example.com",
    ]


def test_refs_skip_a_leftover_grant_of_a_platform_key():
    """Seeding once stored the platform's Firecrawl key like a user's account.

    Every expert may use it without a grant, so listing it would only show the
    platform's key as one of the user's accounts (SECRT-3207).
    """
    platform_key = _api_key_credential("firecrawl-default", "firecrawl")
    own = _api_key_credential("cred-own", "firecrawl")
    grants = [_Grant("firecrawl-default", "firecrawl"), _Grant("cred-own", "firecrawl")]

    refs = _to_refs(grants, [platform_key, own])  # type: ignore[arg-type]

    assert [ref.credential_id for ref in refs] == ["cred-own"]


def test_filter_drops_ungranted_credentials():
    granted = _api_key_credential("cred-granted", "linkedin")
    ungranted = _api_key_credential("cred-ungranted", "notion")

    kept = filter_credentials_for_expert([granted, ungranted], {"cred-granted"})

    assert [c.id for c in kept] == ["cred-granted"]


def test_filter_always_keeps_system_credentials(mocker: pytest_mock.MockFixture):
    """Platform LLM keys carry no grant; filtering them would stop every expert
    from running a single LLM block."""
    mocker.patch(
        "backend.api.features.experts.credentials.is_system_credential",
        side_effect=lambda credential_id: credential_id == "cred-system",
    )
    system = _api_key_credential("cred-system", "openai")
    ungranted = _api_key_credential("cred-ungranted", "notion")

    kept = filter_credentials_for_expert([system, ungranted], set())

    assert [c.id for c in kept] == ["cred-system"]


def test_filter_keeps_the_platform_key_of_a_runnable_sdk_provider():
    """The platform's own Firecrawl key belongs to no user, so there is nothing
    to grant: an expert must reach it without asking (SECRT-3207)."""
    platform_key = _api_key_credential("firecrawl-default", "firecrawl")

    kept = filter_credentials_for_expert([platform_key], set())

    assert [c.id for c in kept] == ["firecrawl-default"]


def test_filter_drops_the_platform_key_of_a_refused_sdk_provider():
    """A provider whose shared key may not run gains nothing from the exemption."""
    refused = _api_key_credential("notion-default", "notion")

    assert filter_credentials_for_expert([refused], set()) == []


def test_filter_with_no_grants_keeps_nothing_user_owned():
    """Deny-by-default: an expert with an empty allow-list reaches nothing."""
    credential = _api_key_credential("cred-1", "linkedin")

    assert filter_credentials_for_expert([credential], set()) == []


@pytest.mark.asyncio
async def test_derivation_reports_incomplete_when_a_workflow_fails(
    mocker: pytest_mock.MockFixture,
):
    """A transient graph-load failure must leave the seed pending.

    Stamping here would freeze an under-seeded allow-list in place, and
    enforcement reads that as "reaches nothing" — blocking every run the
    expert has until someone re-granted by hand.
    """
    mocker.patch("backend.data.graph.get_graph", side_effect=RuntimeError("db is down"))
    expert = SimpleNamespace(
        id="expert-1",
        organizationId="expert-org",
        Workflows=[
            SimpleNamespace(
                id="wf-1",
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=1),
            )
        ],
    )

    derived, is_complete = await _derive_from_workflows("user-1", expert)  # type: ignore[arg-type]

    assert derived == {}
    assert is_complete is False


@pytest.mark.asyncio
async def test_a_workflow_whose_graph_is_gone_still_counts_as_complete(
    mocker: pytest_mock.MockFixture,
):
    """A missing graph resolves to nothing and always will — retrying it every
    read would cost a graph load per header render forever."""
    mocker.patch("backend.data.graph.get_graph", return_value=None)
    expert = SimpleNamespace(
        id="expert-1",
        organizationId="expert-org",
        Workflows=[
            SimpleNamespace(
                id="wf-1",
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=1),
            )
        ],
    )

    derived, is_complete = await _derive_from_workflows("user-1", expert)  # type: ignore[arg-type]

    assert derived == {}
    assert is_complete is True


@pytest.mark.asyncio
async def test_derivation_reads_each_graph_in_the_experts_organization(
    mocker: pytest_mock.MockFixture,
):
    """The hire installs a marketplace workflow in the expert's organization,
    and a read outside it finds no graph: that seeded nothing and stamped the
    seed complete, so the expert never got the keys its workflows match."""
    graph = SimpleNamespace(nodes=[], sub_graphs=[])

    async def get_graph(*_args, organization_id: str | None = None, **_kwargs):
        return graph if organization_id == "expert-org" else None

    mocker.patch("backend.data.graph.get_graph", new=get_graph)
    mocker.patch(
        "backend.copilot.tools.utils.match_user_credentials_to_graph",
        AsyncMock(
            return_value=(
                {"notion": SimpleNamespace(id="cred-notion", provider="notion")},
                {},
            )
        ),
    )
    expert = SimpleNamespace(
        id="expert-1",
        organizationId="expert-org",
        Workflows=[
            SimpleNamespace(
                id="wf-1",
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=1),
            )
        ],
    )

    derived, is_complete = await _derive_from_workflows(
        "user-1", cast(prisma.models.Expert, expert)
    )

    assert derived == {"cred-notion": "notion"}
    assert is_complete is True


@pytest.mark.asyncio
async def test_an_expert_with_no_workflows_seeds_completely():
    expert = SimpleNamespace(id="expert-1", Workflows=[])

    derived, is_complete = await _derive_from_workflows("user-1", expert)  # type: ignore[arg-type]

    assert derived == {}
    assert is_complete is True


@pytest.mark.asyncio
async def test_execution_is_rejected_when_a_credential_was_not_granted(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=AsyncMock(
            expert_allowed_credential_ids=AsyncMock(return_value=["cred-granted"])
        ),
    )

    with pytest.raises(ValueError, match="cred-ungranted"):
        await _enforce_expert_credential_scope(
            "user-1",
            "expert-1",
            {
                "field": CredentialsMetaInput(
                    id="cred-ungranted", provider="notion", type="api_key"
                )
            },
        )


@pytest.mark.asyncio
async def test_execution_is_allowed_when_every_credential_was_granted(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=AsyncMock(
            expert_allowed_credential_ids=AsyncMock(return_value=["cred-granted"])
        ),
    )

    await _enforce_expert_credential_scope(
        "user-1",
        "expert-1",
        {
            "field": CredentialsMetaInput(
                id="cred-granted", provider="linkedin", type="api_key"
            )
        },
    )


@pytest.mark.asyncio
async def test_execution_is_allowed_on_a_platform_key_without_a_grant(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=AsyncMock(
            expert_allowed_credential_ids=AsyncMock(return_value=[])
        ),
    )

    await _enforce_expert_credential_scope(
        "user-1",
        "expert-1",
        {
            "field": CredentialsMetaInput(
                id="firecrawl-default", provider="firecrawl", type="api_key"
            )
        },
    )


@pytest.mark.asyncio
async def test_a_run_with_no_credentials_skips_the_lookup_entirely(
    mocker: pytest_mock.MockFixture,
):
    accessor = mocker.patch("backend.executor.utils.get_experts_db")

    await _enforce_expert_credential_scope("user-1", "expert-1", None)

    accessor.assert_not_called()


@pytest.mark.asyncio
async def test_derivation_includes_picker_credentials_the_user_owns(
    mocker: pytest_mock.MockFixture,
):
    """A ``_credentials_id`` embedded in a picker field is enforced at run time,
    so the seed must offer it or every Drive-backed expert workflow fails."""
    node = SimpleNamespace(
        block=SimpleNamespace(
            input_schema=SimpleNamespace(
                get_auto_credentials_fields=lambda: {
                    "credentials": {
                        "field_name": "spreadsheet",
                        "config": {"provider": "google", "type": "oauth2"},
                    }
                }
            )
        ),
        input_default={
            "spreadsheet": {"_credentials_id": "cred-drive", "name": "sheet"},
            "other": {"_credentials_id": "cred-foreign", "name": "not mine"},
        },
    )
    mocker.patch(
        "backend.data.graph.get_graph",
        return_value=SimpleNamespace(
            nodes=[], sub_graphs=[SimpleNamespace(nodes=[node])]
        ),
    )
    mocker.patch(
        "backend.copilot.tools.utils.match_user_credentials_to_graph",
        AsyncMock(return_value=({}, {})),
    )
    mocker.patch(
        "backend.api.features.experts.credentials._user_credentials",
        AsyncMock(return_value=[_api_key_credential("cred-drive", "google")]),
    )
    expert = SimpleNamespace(
        id="expert-1",
        organizationId="expert-org",
        Workflows=[
            SimpleNamespace(
                id="wf-1",
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=1),
            )
        ],
    )

    derived, is_complete = await _derive_from_workflows("user-1", expert)  # type: ignore[arg-type]

    assert derived == {"cred-drive": "google"}
    assert is_complete is True


@pytest.mark.asyncio
async def test_a_failed_credential_read_leaves_the_seed_pending(
    mocker: pytest_mock.MockFixture,
):
    node = SimpleNamespace(
        block=SimpleNamespace(
            input_schema=SimpleNamespace(
                get_auto_credentials_fields=lambda: {
                    "credentials": {
                        "field_name": "sheet",
                        "config": {"provider": "google"},
                    }
                }
            )
        ),
        input_default={"sheet": {"_credentials_id": "cred-drive"}},
    )
    mocker.patch(
        "backend.data.graph.get_graph",
        return_value=SimpleNamespace(nodes=[node], sub_graphs=[]),
    )
    mocker.patch(
        "backend.copilot.tools.utils.match_user_credentials_to_graph",
        AsyncMock(return_value=({}, {})),
    )
    mocker.patch(
        "backend.api.features.experts.credentials._user_credentials",
        AsyncMock(side_effect=RuntimeError("redis is down")),
    )
    expert = SimpleNamespace(
        id="expert-1",
        organizationId="expert-org",
        Workflows=[
            SimpleNamespace(
                id="wf-1",
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=1),
            )
        ],
    )

    derived, is_complete = await _derive_from_workflows("user-1", expert)  # type: ignore[arg-type]

    assert derived == {}
    assert is_complete is False


@pytest.mark.asyncio
async def test_settling_the_seed_stamps_even_when_derivation_was_incomplete(
    mocker: pytest_mock.MockFixture,
):
    expert = SimpleNamespace(id="expert-1", Workflows=[], credentialsSeededAt=None)
    mocker.patch(
        "backend.api.features.experts.credentials._owned_expert",
        AsyncMock(return_value=expert),
    )
    seed = mocker.patch(
        "backend.api.features.experts.credentials._seed_if_needed", AsyncMock()
    )
    stamp = mocker.patch(
        "backend.api.features.experts.credentials._stamp_seeded", AsyncMock()
    )

    await settle_credential_seed("user-1", "expert-1")

    seed.assert_awaited_once_with("user-1", expert)
    stamp.assert_awaited_once_with("expert-1")


@pytest.mark.asyncio
async def test_a_seeded_expert_is_looked_up_without_its_workflows(
    mocker: pytest_mock.MockFixture,
):
    """Enforcement runs on every expert run, block and MCP call. Once the seed
    is stamped nothing reads the workflows, so loading them there is waste that
    grows with every workflow the expert installs."""
    expert = prisma.models.Expert.model_construct(
        id="expert-1", credentialsSeededAt=datetime.now(timezone.utc)
    )
    find_expert = AsyncMock(return_value=expert)
    mocker.patch.object(
        prisma.models.Expert,
        "prisma",
        return_value=SimpleNamespace(find_first=find_expert),
    )
    mocker.patch.object(
        prisma.models.ExpertCredential,
        "prisma",
        return_value=SimpleNamespace(
            find_many=AsyncMock(return_value=[_Grant("cred-1", "notion")])
        ),
    )

    allowed = await expert_allowed_credential_ids("user-1", "expert-1")

    assert allowed == ["cred-1"]
    find_expert.assert_awaited_once()
    assert "include" not in find_expert.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("workflows_loaded", [True, False])
async def test_a_pending_seed_derives_from_the_expert_workflows(
    mocker: pytest_mock.MockFixture, workflows_loaded: bool
):
    """A pending seed reads the workflows whether or not the caller loaded them:
    the roster loads them itself, an ownership lookup does not."""
    workflow = prisma.models.ExpertWorkflow.model_construct(id="wf-1")
    expert = prisma.models.Expert.model_construct(
        id="expert-1",
        credentialsSeededAt=None,
        Workflows=[workflow] if workflows_loaded else None,
    )
    reread = AsyncMock(return_value=expert.model_copy(update={"Workflows": [workflow]}))
    mocker.patch.object(
        prisma.models.Expert,
        "prisma",
        return_value=SimpleNamespace(find_first=reread),
    )
    derive = mocker.patch(
        "backend.api.features.experts.credentials._derive_from_workflows",
        AsyncMock(return_value=({}, True)),
    )
    mocker.patch("backend.api.features.experts.credentials._stamp_seeded", AsyncMock())

    await _seed_if_needed("user-1", expert)

    assert derive.await_args.args[1].Workflows == [workflow]
    assert reread.await_count == (0 if workflows_loaded else 1)
    if not workflows_loaded:
        # Without the nested LibraryAgent every workflow derives nothing.
        assert reread.await_args.kwargs["include"] == {
            "Workflows": {"include": {"LibraryAgent": True}}
        }


@pytest.mark.asyncio
async def test_a_seed_stamped_since_the_lookup_derives_nothing(
    mocker: pytest_mock.MockFixture,
):
    """``settle_credential_seed`` stamps before the expert installs a workflow.
    A seed that read the expert as pending just before that must not then load
    the newly installed workflow and grant what it needs."""
    expert = prisma.models.Expert.model_construct(
        id="expert-1", credentialsSeededAt=None
    )
    reread = AsyncMock(return_value=None)
    mocker.patch.object(
        prisma.models.Expert,
        "prisma",
        return_value=SimpleNamespace(find_first=reread),
    )
    derive = mocker.patch(
        "backend.api.features.experts.credentials._derive_from_workflows",
        AsyncMock(return_value=({}, True)),
    )

    await _seed_if_needed("user-1", expert)

    assert reread.await_args.kwargs["where"] == {
        "id": "expert-1",
        "credentialsSeededAt": None,
    }
    derive.assert_not_awaited()


def test_refs_carry_the_service_behind_an_mcp_credential():
    from backend.integrations.mcp_catalog import get_mcp_catalog

    linear = next(e for e in get_mcp_catalog() if e.name == "mcp_linear")
    credential = OAuth2Credentials(
        id="cred-mcp",
        provider="mcp",
        title="MCP: mcp.linear.app",
        access_token=SecretStr("t"),
        scopes=[],
        metadata={"mcp_server_url": linear.mcp_server.server_url},
    )

    refs = _to_refs([_Grant("cred-mcp", "mcp")], [credential])  # type: ignore[arg-type]

    assert refs[0].service == "linear"
    assert refs[0].service_name == "Linear"
    assert refs[0].service_icon == linear.mcp_server.icon_id


def test_refs_carry_the_provider_as_service_for_a_block_credential():
    refs = _to_refs(  # type: ignore[arg-type]
        [_Grant("cred-1", "notion")], [_api_key_credential("cred-1", "notion")]
    )
    assert refs[0].service == "notion"
    assert refs[0].service_icon == "notion"
