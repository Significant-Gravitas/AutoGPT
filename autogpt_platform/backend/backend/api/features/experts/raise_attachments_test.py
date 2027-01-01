from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import prisma.errors
import prisma.models
import pytest

from backend.api.features.experts import raise_attachments
from backend.api.features.experts.models import RaiseAttachment
from backend.util.exceptions import NotFoundError


def _transaction_losing_the_insert():
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            find_first=AsyncMock(
                return_value=SimpleNamespace(
                    id="expert-1", organizationId="business-org", teamId="default-team"
                )
            )
        ),
        expertworkflow=SimpleNamespace(
            find_first=AsyncMock(return_value=None),
            create=AsyncMock(side_effect=prisma.errors.UniqueViolationError({})),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    return fake_transaction


@asynccontextmanager
async def _marketplace_install_race(existing: object | None):
    """Marketplace install where a concurrent raise already made the row."""
    workflow_client = SimpleNamespace(find_first=AsyncMock(return_value=existing))
    version_client = SimpleNamespace(
        find_unique=AsyncMock(
            return_value=SimpleNamespace(
                id="slv-1", agentGraphId="agent-graph-1", agentGraphVersion=1
            )
        )
    )

    @asynccontextmanager
    async def allow_attachment(*_args, **_kwargs):
        yield

    with (
        patch.object(raise_attachments, "resolve_skill_registry_scope", AsyncMock()),
        patch.object(raise_attachments, "lock_agent_graph_rows", AsyncMock()),
        patch.object(
            raise_attachments, "transaction", _transaction_losing_the_insert()
        ),
        patch.object(
            raise_attachments.library_db,
            "is_store_listing_version_available_for_install",
            new_callable=AsyncMock,
            return_value=True,
        ),
        patch.object(
            raise_attachments.library_db,
            "add_store_agent_to_library_in_transaction",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(id="library-agent-1"),
        ) as add_to_library,
        patch.object(
            prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
        ),
        patch.object(
            prisma.models.StoreListingVersion,
            "prisma",
            return_value=version_client,
        ),
        patch.object(
            raise_attachments,
            "agent_graph_attachment_barrier",
            allow_attachment,
        ),
    ):
        yield workflow_client, add_to_library


async def test_install_marketplace_workflow_accepts_concurrent_winner():
    winner = SimpleNamespace(id="workflow-1")

    async with _marketplace_install_race(winner) as (workflow_client, add):
        await raise_attachments.install_marketplace_workflow(
            "user-1", "expert-1", "slv-1"
        )

    workflow_client.find_first.assert_awaited_once()
    # The workflow is installed in the expert's own organization and team, read
    # in the install's transaction, and handed in.
    assert (
        add.await_args.kwargs["organization_id"],
        add.await_args.kwargs["team_id"],
    ) == (
        "business-org",
        "default-team",
    )


async def test_install_marketplace_workflow_reraises_race_without_winner():
    async with _marketplace_install_race(None) as (workflow_client, _):
        with pytest.raises(prisma.errors.UniqueViolationError):
            await raise_attachments.install_marketplace_workflow(
                "user-1", "expert-1", "slv-1"
            )

    workflow_client.find_first.assert_awaited_once()


def _hub_skill(slug: str) -> raise_attachments.ResolvedSkill:
    return raise_attachments.ResolvedSkill(
        attachment=RaiseAttachment(kind="skill", source="marketplace", id=slug),
        name=slug,
        marketplace_slug=slug,
    )


async def test_install_marketplace_skills_reports_a_withdrawn_listing():
    """The real race: the listing passed resolve_attachments and was pulled
    before the install, which is `unavailable` rather than a failed install."""
    with patch.object(
        raise_attachments.skill_db,
        "install_marketplace_skill",
        new_callable=AsyncMock,
        side_effect=NotFoundError("gone"),
    ):
        failures = await raise_attachments.install_marketplace_skills(
            "user-1", "expert-1", [_hub_skill("seo-playbook")]
        )

    assert [(f.kind, f.source, f.id, f.reason) for f in failures] == [
        ("skill", "marketplace", "seo-playbook", "unavailable")
    ]


async def test_install_marketplace_skills_reports_a_broken_install():
    with patch.object(
        raise_attachments.skill_db,
        "install_marketplace_skill",
        new_callable=AsyncMock,
        side_effect=RuntimeError("disk full"),
    ):
        failures = await raise_attachments.install_marketplace_skills(
            "user-1", "expert-1", [_hub_skill("seo-playbook")]
        )

    assert [f.reason for f in failures] == ["installation_failed"]


@pytest.mark.parametrize("is_starter", [False, True])
async def test_install_marketplace_skills_counts_only_explicit_installs(
    is_starter: bool,
):
    marketplace = _hub_skill("seo-playbook").model_copy(
        update={"is_starter": is_starter}
    )
    library = raise_attachments.ResolvedSkill(
        attachment=RaiseAttachment(kind="skill", source="library", id="my-skill"),
        name="my-skill",
    )
    with patch.object(
        raise_attachments.skill_db,
        "install_marketplace_skill",
        new_callable=AsyncMock,
    ) as install:
        failures = await raise_attachments.install_marketplace_skills(
            "user-1", "expert-1", [marketplace, library]
        )

    assert failures == []
    install.assert_awaited_once_with(
        "user-1", "seo-playbook", expert_id="expert-1", count_install=not is_starter
    )


async def test_resolve_skill_addresses_a_hub_listing_by_slug():
    """The name on the row has to be the slug the install names the copy
    after, or the folder and Expert.skills disagree."""
    attachment = RaiseAttachment(
        kind="skill", source="marketplace", id=" SEO-Playbook "
    )
    with patch.object(
        raise_attachments.skill_db,
        "get_marketplace_skill",
        new_callable=AsyncMock,
    ) as get_skill:
        resolved = await raise_attachments.resolve_attachments("user-1", [attachment])

    get_skill.assert_awaited_once_with("seo-playbook")
    assert [(s.name, s.marketplace_slug) for s in resolved.skills] == [
        ("seo-playbook", "seo-playbook")
    ]
    assert resolved.library_skill_names == []


@pytest.mark.parametrize(
    "library_id, library_name",
    [("seo-playbook", "seo-playbook"), (" SEO-Playbook ", "SEO Playbook")],
)
async def test_starter_does_not_replace_an_explicit_library_skill_in_its_folder(
    library_id: str, library_name: str
):
    attachment = RaiseAttachment(kind="skill", source="library", id=library_id)
    with patch.object(
        raise_attachments,
        "_resolve_skill",
        return_value=raise_attachments.ResolvedSkill(
            attachment=attachment, name=library_name
        ),
    ):
        resolved = await raise_attachments.resolve_attachments(
            "user-1",
            [attachment],
            starter_skill_slugs=["seo-playbook", "invoice-reminders"],
        )

    assert resolved.skill_names == [library_name, "invoice-reminders"]
    assert resolved.library_skill_names == [library_name]


async def test_resolve_skill_rejects_a_listing_that_is_not_there():
    attachment = RaiseAttachment(kind="skill", source="marketplace", id="ghost")
    with patch.object(
        raise_attachments.skill_db,
        "get_marketplace_skill",
        new_callable=AsyncMock,
        side_effect=NotFoundError("no listing"),
    ):
        with pytest.raises(raise_attachments.RaiseAttachmentUnavailableError):
            await raise_attachments.resolve_attachments("user-1", [attachment])
