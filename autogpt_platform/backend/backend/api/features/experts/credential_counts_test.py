from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import prisma.enums
import prisma.models
import pytest

from backend.api.features.experts import credential_counts, experts_db
from backend.api.features.experts.models import Expert


@pytest.mark.asyncio
async def test_lists_live_credential_providers_in_one_owner_scoped_batch():
    experts = [
        _hired("expert-1", "owner-1"),
        _hired("expert-2", "owner-1"),
        _hired("foreign", "owner-2"),
    ]
    grant_query = AsyncMock(
        return_value=[
            SimpleNamespace(expertId="expert-1", credentialId="live-1"),
            SimpleNamespace(expertId="expert-1", credentialId="deleted"),
            SimpleNamespace(expertId="expert-2", credentialId="live-1"),
            SimpleNamespace(expertId="expert-2", credentialId="live-2"),
        ]
    )
    with (
        patch.object(credential_counts, "_seed_if_needed", new=AsyncMock()) as seed,
        patch.object(
            credential_counts,
            "_user_credentials",
            new=AsyncMock(
                return_value=[
                    SimpleNamespace(id="live-1", provider="github"),
                    SimpleNamespace(id="live-2", provider="notion"),
                ]
            ),
        ) as credentials,
        patch.object(
            prisma.models.ExpertCredential,
            "prisma",
            return_value=SimpleNamespace(find_many=grant_query),
        ),
    ):
        providers = await credential_counts.expert_credential_providers(
            "owner-1", experts
        )

    # One entry per live grant, so the count is the length and a provider
    # granted twice appears twice.
    assert providers == {"expert-1": ["github"], "expert-2": ["github", "notion"]}
    assert seed.await_count == 2
    for call in seed.await_args_list:
        assert call.args[0] == "owner-1"
        assert call.args[1].ownerUserId == "owner-1"
    credentials.assert_awaited_once_with("owner-1", None)
    # A fixed order is what makes "first-seen" mean the same thing on every
    # load, so the card's logos do not reshuffle.
    grant_query.assert_awaited_once_with(
        where={"expertId": {"in": ["expert-1", "expert-2"]}},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )


@pytest.mark.asyncio
async def test_a_grant_resolves_only_against_its_experts_organization():
    experts = [
        _hired("expert-a", "owner-1", "org-a"),
        _hired("expert-b", "owner-1", "org-b"),
    ]
    credentials_by_org = {
        "org-a": [SimpleNamespace(id="cred-a", provider="github")],
        "org-b": [SimpleNamespace(id="cred-b", provider="notion")],
    }

    async def org_credentials(user_id: str, organization_id: str | None):
        assert user_id == "owner-1"
        return credentials_by_org[organization_id or ""]

    grants = [
        SimpleNamespace(expertId="expert-a", credentialId="cred-a"),
        # A grant naming the other organization's credential shows nothing.
        SimpleNamespace(expertId="expert-a", credentialId="cred-b"),
        SimpleNamespace(expertId="expert-b", credentialId="cred-b"),
    ]
    with (
        patch.object(credential_counts, "_seed_if_needed", new=AsyncMock()),
        patch.object(
            credential_counts,
            "_user_credentials",
            new=AsyncMock(side_effect=org_credentials),
        ) as credentials,
        patch.object(
            prisma.models.ExpertCredential,
            "prisma",
            return_value=SimpleNamespace(find_many=AsyncMock(return_value=grants)),
        ),
    ):
        providers = await credential_counts.expert_credential_providers(
            "owner-1", experts
        )

    assert providers == {"expert-a": ["github"], "expert-b": ["notion"]}
    assert sorted(call.args for call in credentials.await_args_list) == [
        ("owner-1", "org-a"),
        ("owner-1", "org-b"),
    ]


@pytest.mark.asyncio
async def test_an_mcp_grant_is_listed_under_its_service_icon():
    from pydantic import SecretStr

    from backend.data.model import OAuth2Credentials
    from backend.integrations.mcp_catalog import get_mcp_catalog

    linear = next(e for e in get_mcp_catalog() if e.name == "mcp_linear")
    mcp = OAuth2Credentials(
        id="mcp-1",
        provider="mcp",
        title="MCP: mcp.linear.app",
        access_token=SecretStr("t"),
        scopes=[],
        metadata={"mcp_server_url": linear.mcp_server.server_url},
    )
    experts = [_hired("expert-1", "owner-1")]
    with (
        patch.object(credential_counts, "_seed_if_needed", new=AsyncMock()),
        patch.object(
            credential_counts,
            "_user_credentials",
            new=AsyncMock(
                return_value=[mcp, SimpleNamespace(id="live-2", provider="notion")]
            ),
        ),
        patch.object(
            prisma.models.ExpertCredential,
            "prisma",
            return_value=SimpleNamespace(
                find_many=AsyncMock(
                    return_value=[
                        SimpleNamespace(expertId="expert-1", credentialId="mcp-1"),
                        SimpleNamespace(expertId="expert-1", credentialId="live-2"),
                    ]
                )
            ),
        ),
    ):
        providers = await credential_counts.expert_credential_providers(
            "owner-1", experts
        )

    assert providers == {"expert-1": [linear.mcp_server.icon_id, "notion"]}


@pytest.mark.asyncio
async def test_empty_roster_skips_credential_reads():
    with patch.object(
        credential_counts, "_user_credentials", new=AsyncMock()
    ) as credentials:
        assert await credential_counts.expert_credential_providers("owner-1", []) == {}
    credentials.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_metrics", [True, False])
@pytest.mark.parametrize("count_error", [False, True])
async def test_roster_includes_providers_only_when_metrics_are_requested(
    with_metrics, count_error
):
    # Hired into the owner's organization, which they may still view.
    row = prisma.models.Expert.model_construct(
        id="expert-1", ownerUserId="owner-1", organizationId="org-1"
    )
    client = SimpleNamespace(find_many=AsyncMock(return_value=[row]))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=client),
        patch.object(
            experts_db, "has_live_resource_access", new=AsyncMock(return_value=True)
        ),
        patch.object(experts_db, "_latest_runs", new=AsyncMock(return_value={})),
        patch.object(experts_db, "_weekly_spends", new=AsyncMock(return_value={})),
        patch.object(
            experts_db, "_to_model", return_value=Expert.model_construct(id=row.id)
        ),
        patch.object(
            experts_db,
            "expert_credential_providers",
            new=AsyncMock(
                return_value={row.id: ["github", "github", "notion"]},
                side_effect=(
                    RuntimeError("credentials unavailable") if count_error else None
                ),
            ),
        ) as counts,
    ):
        roster = await experts_db.list_experts(
            "owner-1", with_metrics=with_metrics, organization_id="org-1"
        )

    assert client.find_many.await_args.kwargs["where"]["ownerUserId"] == "owner-1"
    has_metrics = with_metrics and not count_error
    assert roster[0].credential_count == (3 if has_metrics else 0)
    # Distinct, first-seen order: the card shows one logo per provider.
    assert roster[0].credential_providers == (
        ["github", "notion"] if has_metrics else []
    )
    if with_metrics:
        counts.assert_awaited_once_with("owner-1", [row])
    else:
        counts.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("include_credentials", [True, False])
@pytest.mark.parametrize("count_error", [False, True])
async def test_single_expert_includes_providers_only_when_asked(
    include_credentials, count_error
):
    # Hired into the owner's organization, which they may still view.
    row = prisma.models.Expert.model_construct(
        id="expert-1", ownerUserId="owner-1", organizationId="org-1"
    )
    client = SimpleNamespace(find_first=AsyncMock(return_value=row))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=client),
        patch.object(
            experts_db, "has_live_resource_access", new=AsyncMock(return_value=True)
        ),
        patch.object(experts_db, "_latest_runs", new=AsyncMock(return_value={})),
        patch.object(experts_db, "get_weekly_spend", new=AsyncMock(return_value=0)),
        patch.object(
            experts_db, "_to_model", return_value=Expert.model_construct(id=row.id)
        ),
        patch.object(
            experts_db,
            "expert_credential_providers",
            new=AsyncMock(
                return_value={row.id: ["github", "github", "notion"]},
                side_effect=(
                    RuntimeError("credentials unavailable") if count_error else None
                ),
            ),
        ) as counts,
    ):
        expert = await experts_db.get_expert(
            "owner-1", row.id, include_credentials=include_credentials
        )

    assert expert is not None
    assert client.find_first.await_args.kwargs["where"]["ownerUserId"] == "owner-1"
    has_credentials = include_credentials and not count_error
    # The expert page header shows the same logos as the team card.
    assert expert.credential_count == (3 if has_credentials else 0)
    assert expert.credential_providers == (
        ["github", "notion"] if has_credentials else []
    )
    if include_credentials:
        counts.assert_awaited_once_with("owner-1", [row])
    else:
        counts.assert_not_awaited()


def _hired(
    expert_id: str, owner: str, organization_id: str | None = None
) -> prisma.models.Expert:
    return prisma.models.Expert.model_construct(
        id=expert_id,
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId=owner,
        organizationId=organization_id,
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
    )
